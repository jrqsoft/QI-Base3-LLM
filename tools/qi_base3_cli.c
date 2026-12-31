/*
 * QI-Base3-LLM — CLI Tool (create / bench / info)
 *
 * Usage:
 *   qi-base3 create <out.tdb3> <tiny|125m|500m|1.5b>
 *   qi-base3 bench  <model.tdb3> [n_tokens] [n_threads]
 *   qi-base3 info   <model.tdb3>
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "../src/qi_base3.h"
#include "../src/qi_b3_plastic.h"
#include "../src/qi_formula.h"
#include "../src/qi_kb.h"
#include "../src/qi_math_eval.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
}

static int fill_preset(const char *name, qi_b3_header_t *cfg) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->rms_eps    = 1e-6f;
    cfg->rope_theta = 1000000.0f;
    cfg->flags      = QI_TDB3_FLAG_TIED_EMBED;

    if (strcmp(name, "tiny") == 0) {
        cfg->vocab_size  = 4096u;
        cfg->dim         = 512u;
        cfg->hidden_dim  = 1536u;
        cfg->n_layers    = 6u;
        cfg->n_heads     = 8u;
        cfg->n_kv_heads  = 2u;
        cfg->max_seq_len = 512u;
        return 0;
    }
    if (strcmp(name, "125m") == 0) {
        cfg->vocab_size  = 32000u;
        cfg->dim         = 768u;
        cfg->hidden_dim  = 2048u;
        cfg->n_layers    = 12u;
        cfg->n_heads     = 12u;
        cfg->n_kv_heads  = 4u;
        cfg->max_seq_len = 1024u;
        return 0;
    }
    if (strcmp(name, "500m") == 0) {
        /* Qwen 2.5 0.5B-class shape (dim=896, hdim=4864, 24L, 14H/2KV) */
        cfg->vocab_size  = 32000u;
        cfg->dim         = 896u;
        cfg->hidden_dim  = 4864u;
        cfg->n_layers    = 24u;
        cfg->n_heads     = 14u;
        cfg->n_kv_heads  = 2u;
        cfg->max_seq_len = 2048u;
        return 0;
    }
    if (strcmp(name, "1.5b") == 0) {
        /* Qwen 2.5 1.5B-class shape (dim=1536, hdim=8960, 28L, 12H/2KV) */
        cfg->vocab_size  = 32000u;
        cfg->dim         = 1536u;
        cfg->hidden_dim  = 8960u;
        cfg->n_layers    = 28u;
        cfg->n_heads     = 12u;
        cfg->n_kv_heads  = 2u;
        cfg->max_seq_len = 2048u;
        return 0;
    }
    return -1;
}

static void print_info(const qi_b3_header_t *h) {
    double mb = (double)h->total_bytes / (1024.0 * 1024.0);
    printf("QI-Base3-LLM (.tdb3 v%u)\n", h->version);
    printf("  Size on disk: %.2f MiB (%.0f bytes, 3.5 bits/weight Base-3 bitplanes)\n",
           mb, (double)h->total_bytes);
    printf("  Architecture: %u layers | dim=%u | hidden=%u | heads=%u (kv=%u) | vocab=%u | ctx=%u\n",
           h->n_layers, h->dim, h->hidden_dim, h->n_heads, h->n_kv_heads, h->vocab_size, h->max_seq_len);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage:\n"
                "  %s create    <out.tdb3> <tiny|125m|500m|1.5b>\n"
                "  %s bench     <model.tdb3> [n_tokens] [n_threads]\n"
                "  %s info      <model.tdb3>\n"
                "  %s math      \"<expressao>\"\n"
                "  %s ask       \"<pergunta>\" [manual1.json ...]\n"
                "  %s teach     <vault.tdb3p> \"<padrao>\" \"<resposta ou [[CALC:...]]>\"\n"
                "  %s ask-vault <vault.tdb3p> \"<pergunta>\"\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "teach") == 0) {
        if (argc < 5) {
            fprintf(stderr, "Usage: %s teach <vault.tdb3p> \"<padrao>\" \"<resposta>\"\n", argv[0]);
            return 1;
        }
        qi_b3p_db_t db;
        if (qi_b3p_open(argv[2], &db) != 0) {
            fprintf(stderr, "Cannot open .tdb3p vault: %s\n", argv[2]);
            return 1;
        }
        if (qi_b3p_stage(&db, argv[3], argv[4], 0u) != 0 || qi_b3p_commit_certa(&db) != 0) {
            fprintf(stderr, "Failed to stage/commit to .tdb3p vault.\n");
            qi_b3p_close(&db);
            return 1;
        }
        printf("✅ Gravado no Flash Base-3 (.tdb3p): %u neurônios | tail_off64=%llu\n",
               db.hdr.record_count, (unsigned long long)db.hdr.tail_off64);
        qi_b3p_close(&db);
        return 0;
    }

    if (strcmp(argv[1], "ask-vault") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s ask-vault <vault.tdb3p> \"<pergunta>\"\n", argv[0]);
            return 1;
        }
        const char *q = argv[3];
        char ans[512];
        uint64_t t0 = now_ns();
        if (qi_math_try_eval(q, ans, sizeof(ans))) {
            printf("🧮 Coprocessador C11 (%llu us): %s\n", (unsigned long long)((now_ns() - t0) / 1000u), ans);
            return 0;
        }
        qi_b3p_db_t db;
        if (qi_b3p_open(argv[2], &db) != 0) {
            fprintf(stderr, "Cannot open .tdb3p vault: %s\n", argv[2]);
            return 1;
        }
        qi_b3p_result_t res;
        t0 = now_ns();
        int hit = qi_b3p_query(&db, q, &res);
        uint64_t us = (now_ns() - t0) / 1000u;
        qi_b3p_close(&db);
        if (hit) {
            printf("⚡ Base-3 Flash-as-RAM (off64=0x%llX, %u saltos, sim=%.2f, calc=%d, %llu us): %s\n",
                   (unsigned long long)res.jump_off64, res.hops, res.similarity,
                   res.calc_executed, (unsigned long long)us, res.answer);
            return 0;
        }
        if (qi_formula_try_solve(q, ans, sizeof(ans))) {
            printf("📐 Quarentena Fórmulas C11 (%llu us): %s\n", (unsigned long long)((now_ns() - t0) / 1000u), ans);
            return 0;
        }
        printf("🧪 MISS (%llu us): não achei no .tdb3p — você pode me ensinar com `teach`!\n",
               (unsigned long long)us);
        return 2;
    }

    if (strcmp(argv[1], "ask") == 0) {
        const char *q = argv[2];
        char math_ans[512];
        uint64_t tm0 = now_ns();
        if (qi_math_try_eval(q, math_ans, sizeof(math_ans))) {
            uint64_t us = (now_ns() - tm0) / 1000u;
            printf("🧮 Coprocessador C11 (%llu us): %s\n", (unsigned long long)us, math_ans);
            return 0;
        }
        if (qi_formula_try_solve(q, math_ans, sizeof(math_ans))) {
            uint64_t us = (now_ns() - tm0) / 1000u;
            printf("📐 Quarentena Fórmulas C11 (%llu us): %s\n", (unsigned long long)us, math_ans);
            return 0;
        }
        qi_kb_t kb;
        qi_kb_init(&kb);
        for (int i = 3; i < argc; ++i) {
            qi_kb_load_json(&kb, argv[i]);
        }
        if (argc == 3) {
            qi_kb_load_json(&kb, "manuals/arm64-cortex.json");
            qi_kb_load_json(&kb, "manuals/x86-64-baremetal.json");
        }
        qi_kb_hit_t hits[2];
        uint64_t t0 = now_ns();
        size_t nh = qi_kb_query(&kb, q, hits, 2u);
        uint64_t us = (now_ns() - t0) / 1000u;
        if (nh == 0) {
            printf("🧪 MISS (%llu us, %zu lições): não encontrado nos manuais.\n",
                   (unsigned long long)us, kb.count);
        } else {
            for (size_t i = 0; i < nh; ++i) {
                printf("⚡ [%s · %s] (%llu us): %s\n",
                       hits[i].entry->area ? hits[i].entry->area : "Manual",
                       hits[i].entry->subarea ? hits[i].entry->subarea : "",
                       (unsigned long long)us,
                       hits[i].entry->resposta);
            }
        }
        qi_kb_free(&kb);
        return (nh > 0) ? 0 : 2;
    }

    if (strcmp(argv[1], "math") == 0) {
        char ans[512];
        uint64_t t0 = now_ns();
        int ok = qi_math_try_eval(argv[2], ans, sizeof(ans));
        if (!ok) ok = qi_formula_try_solve(argv[2], ans, sizeof(ans));
        uint64_t us = (now_ns() - t0) / 1000u;
        if (ok) {
            printf("🧮 Coprocessador C11 (%llu us): %s\n", (unsigned long long)us, ans);
            return 0;
        }
        printf("Não é expressão matemática pura -> rotear para Flash/LLM.\n");
        return 2;
    }

    if (strcmp(argv[1], "create") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Missing preset (tiny|125m|500m|1.5b)\n");
            return 1;
        }
        qi_b3_header_t cfg;
        if (fill_preset(argv[3], &cfg) != 0) {
            fprintf(stderr, "Unknown preset: %s\n", argv[3]);
            return 1;
        }
        printf("Creating %s (%s preset, %.2f MiB)...\n",
               argv[2], argv[3], (double)qi_b3_calc_file_bytes(&cfg) / (1024.0 * 1024.0));
        uint64_t t0 = now_ns();
        int rc = qi_b3_create_synthetic_file(argv[2], &cfg, UINT64_C(0x5149423332303236));
        if (rc != 0) {
            fprintf(stderr, "Failed to create .tdb3 (rc=%d)\n", rc);
            return 1;
        }
        printf("Done in %.2f s.\n", (double)(now_ns() - t0) / 1e9);
        return 0;
    }

    if (strcmp(argv[1], "info") == 0) {
        qi_b3_model_t m;
        if (qi_b3_model_open(argv[2], &m) != 0) {
            fprintf(stderr, "Cannot open %s\n", argv[2]);
            return 1;
        }
        print_info(&m.hdr);
        qi_b3_model_close(&m);
        return 0;
    }

    if (strcmp(argv[1], "bench") == 0) {
        uint32_t n_tokens  = (argc >= 4) ? (uint32_t)atoi(argv[3]) : 24u;
        uint32_t n_threads = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 4u;
        if (n_tokens == 0u) n_tokens = 16u;
        if (n_threads == 0u) n_threads = 1u;

        qi_b3_model_t m;
        if (qi_b3_model_open(argv[2], &m) != 0) {
            fprintf(stderr, "Cannot open %s\n", argv[2]);
            return 1;
        }
        print_info(&m.hdr);

        qi_b3_state_t st;
        if (qi_b3_state_init(&st, &m, n_tokens + 4u, n_threads) != 0) {
            fprintf(stderr, "State allocation failed\n");
            qi_b3_model_close(&m);
            return 1;
        }

        /* Warmup 1 token */
        (void)qi_b3_forward_token(&m, &st, 1u, 0u);

        uint32_t tok = 1u;
        uint64_t t0 = now_ns();
        for (uint32_t p = 1u; p <= n_tokens; ++p) {
            const float *logits = qi_b3_forward_token(&m, &st, tok, p);
            tok = qi_b3_argmax(logits, m.hdr.vocab_size);
        }
        double sec = (double)(now_ns() - t0) / 1e9;
        double tps = (double)n_tokens / sec;
        double gb_s = ((double)m.hdr.total_bytes * (double)n_tokens) / (sec * 1e9);

        printf("Benchmark (%u threads, %u tokens):\n", n_threads, n_tokens);
        printf("  Speed:      %.2f tok/s (%.2f ms/tok)\n", tps, (sec * 1000.0) / (double)n_tokens);
        printf("  Bandwidth:  %.2f GB/s effective Flash-as-RAM scan\n", gb_s);

        qi_b3_state_free(&st);
        qi_b3_model_close(&m);
        return 0;
    }

    fprintf(stderr, "Unknown command: %s\n", argv[1]);
    return 1;
}
