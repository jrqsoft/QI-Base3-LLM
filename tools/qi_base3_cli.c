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
#include "../src/qi_bpe.h"
#include "../src/qi_c_vm.h"
#include "../src/qi_cpu_sim.h"
#include "../src/qi_formula.h"
#include "../src/qi_gguf2tdb3.h"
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

static void cli_convert_progress(int pct, const char *stage, void *ctx) {
    (void)ctx;
    printf("\r  [%3d%%] %-48s", pct, stage ? stage : "");
    fflush(stdout);
    if (pct >= 100) printf("\n");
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
    printf("  Size on disk: %.2f MiB (%.0f bytes, 3^3=27-level balanced Base-3 bitplanes)\n",
           mb, (double)h->total_bytes);
    printf("  Architecture: %u layers | dim=%u | hidden=%u | heads=%u (kv=%u) | vocab=%u | ctx=%u | flags=0x%X\n",
           h->n_layers, h->dim, h->hidden_dim, h->n_heads, h->n_kv_heads, h->vocab_size, h->max_seq_len, h->flags);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage:\n"
                "  %s convert   <in.gguf> <out.tdb3>\n"
                "  %s chat      <model.tdb3> \"<pergunta>\" [max_tokens] [n_threads]\n"
                "  %s create    <out.tdb3> <tiny|125m|500m|1.5b>\n"
                "  %s bench     <model.tdb3> [n_tokens] [n_threads]\n"
                "  %s info      <model.tdb3>\n"
                "  %s math      \"<expressao>\"\n"
                "  %s ask       \"<pergunta>\" [manual1.json ...]\n"
                "  %s teach     <vault.tdb3p> \"<padrao>\" \"<resposta ou [[CALC:...]]>\"\n"
                "  %s ask-vault <vault.tdb3p> \"<pergunta>\"\n"
                "  %s sim       <arm64|x86> \"<instrucoes ; ...>\"\n"
                "  %s disasm    \"<bloco objdump ou assembly>\"\n"
                "  %s run-c     \"<codigo main.c>\"\n",
                argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
        return 1;
    }

    if (strcmp(argv[1], "run-c") == 0) {
        qi_cvm_result_t res;
        uint64_t t0 = now_ns();
        int ok = qi_cvm_run(argv[2], &res);
        uint64_t us = (now_ns() - t0) / 1000u;
        if (ok) {
            printf("%s", res.stdout_buf);
            if (res.stdout_buf[0] && res.stdout_buf[strlen(res.stdout_buf) - 1u] != '\n') printf("\n");
            printf("[QI C-VM · %llu us · %u passos · exit=%lld]\n",
                   (unsigned long long)us, res.steps, (long long)res.exit_code);
            return 0;
        } else {
            fprintf(stderr, "Erro C-VM: %s\n", res.error_msg);
            return 1;
        }
    }

    if (strcmp(argv[1], "sim") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s sim <arm64|x86> \"<instrucoes>\"\n", argv[0]);
            return 1;
        }
        qi_cpu_arch_t arch = (strcmp(argv[2], "x86") == 0 || strcmp(argv[2], "x86_64") == 0)
                             ? QI_CPU_ARCH_X86_64 : QI_CPU_ARCH_ARM64;
        qi_cpu_sim_t sim;
        qi_sim_init(&sim, arch);
        qi_sim_run(&sim, argv[3]);
        char out[8192];
        qi_sim_format_table(&sim, out, sizeof(out));
        printf("%s", out);
        return 0;
    }

    if (strcmp(argv[1], "disasm") == 0) {
        char out[8192];
        qi_sim_explain_disasm(argv[2], out, sizeof(out));
        printf("%s", out);
        return 0;
    }

    if (strcmp(argv[1], "convert") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s convert <in.gguf> <out.tdb3>\n", argv[0]);
            return 1;
        }
        char err[256];
        uint64_t t0 = now_ns();
        int rc = qi_gguf_to_tdb3(argv[2], argv[3], cli_convert_progress, NULL, err, sizeof(err));
        if (rc != 0) {
            fprintf(stderr, "\nConversion failed (rc=%d): %s\n", rc, err);
            return 1;
        }
        double sec = (double)(now_ns() - t0) / 1e9;
        qi_b3_model_t m;
        if (qi_b3_model_open(argv[3], &m) == 0) {
            print_info(&m.hdr);
            qi_b3_model_close(&m);
        }
        printf("Converted in %.2f s.\n", sec);
        return 0;
    }

    if (strcmp(argv[1], "chat") == 0) {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s chat <model.tdb3> \"<pergunta>\" [max_tokens] [n_threads]\n", argv[0]);
            return 1;
        }
        const char *q = argv[3];
        uint32_t max_new = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 80u;
        uint32_t n_threads = (argc >= 6) ? (uint32_t)atoi(argv[5]) : 4u;
        if (max_new == 0u) max_new = 64u;
        if (n_threads == 0u) n_threads = 1u;

        /* Layer 0: Deterministic ALU + Formula Quarantine BEFORE neural model! */
        char alu_ans[512];
        uint64_t ta0 = now_ns();
        if (qi_math_try_eval(q, alu_ans, sizeof(alu_ans)) || qi_formula_try_solve(q, alu_ans, sizeof(alu_ans))) {
            printf("🧮 Coprocessador C11 (%llu us): %s\n",
                   (unsigned long long)((now_ns() - ta0) / 1000u), alu_ans);
            return 0;
        }

        qi_b3_model_t m;
        if (qi_b3_model_open(argv[2], &m) != 0) {
            fprintf(stderr, "Cannot open .tdb3 model: %s\n", argv[2]);
            return 1;
        }
        qi_bpe_t tok;
        if (qi_bpe_load_from_model(&tok, &m) != 0) {
            fprintf(stderr, "Model has no embedded BPE vocabulary.\n");
            qi_b3_model_close(&m);
            return 1;
        }

        uint32_t prompt_ids[512];
        const char *sys = "Você é o QI, assistente local em português. Responda de forma clara e curta.";
        size_t n_prompt = qi_bpe_encode_chatml(&tok, sys, q, prompt_ids, 512u);

        qi_b3_state_t st;
        if (qi_b3_state_init(&st, &m, (uint32_t)(n_prompt + max_new + 8u), n_threads) != 0) {
            fprintf(stderr, "State allocation failed\n");
            qi_bpe_free(&tok);
            qi_b3_model_close(&m);
            return 1;
        }

        uint64_t tp0 = now_ns();
        for (size_t i = 0; i + 1u < n_prompt; ++i) {
            (void)qi_b3_forward_token_opts(&m, &st, prompt_ids[i], (uint32_t)i, 0);
        }
        const float *logits = qi_b3_forward_token_opts(&m, &st, prompt_ids[n_prompt - 1u], (uint32_t)(n_prompt - 1u), 1);
        double prefill_s = (double)(now_ns() - tp0) / 1e9;

        uint32_t recent[64];
        size_t n_recent = 0;
        uint32_t next_tok = qi_b3_sample_greedy_penalized(st.logits, m.hdr.vocab_size, recent, n_recent, 1.15f);
        (void)logits;

        printf("🧬 QI-Base3-LLM (%u threads | prefill %zu toks em %.2fs):\n", n_threads, n_prompt, prefill_s);
        uint64_t tg0 = now_ns();
        uint32_t gen = 0;
        for (; gen < max_new; ++gen) {
            if (next_tok == tok.eos_id || (tok.im_end_id > 0u && next_tok == tok.im_end_id)) break;
            const char *piece = NULL;
            size_t plen = qi_bpe_decode_piece(&tok, next_tok, &piece);
            if (plen > 0u) {
                fwrite(piece, 1u, plen, stdout);
                fflush(stdout);
            }
            if (n_recent < 64u) recent[n_recent++] = next_tok;
            else { memmove(recent, recent + 1, 63u * sizeof(uint32_t)); recent[63] = next_tok; }

            (void)qi_b3_forward_token_opts(&m, &st, next_tok, (uint32_t)(n_prompt + gen), 1);
            next_tok = qi_b3_sample_greedy_penalized(st.logits, m.hdr.vocab_size, recent, n_recent, 1.15f);
        }
        double gen_s = (double)(now_ns() - tg0) / 1e9;
        printf("\n\n[%u tokens em %.2f s -> %.2f tok/s | 0 MUL / 0 float Base-3]\n",
               gen, gen_s, gen_s > 0.0 ? (double)gen / gen_s : 0.0);

        qi_b3_state_free(&st);
        qi_bpe_free(&tok);
        qi_b3_model_close(&m);
        return 0;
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
