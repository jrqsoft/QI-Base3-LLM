/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_b3_plastic.h — Flash-as-RAM Base-3 Plastic Neural Vault (.tdb3p)
 *
 * Implements the user's architecture directly inside the Flash database:
 *  - Neural weights / semantic prototypes live INSIDE the Flash file (.tdb3p),
 *    NEVER bloating RAM.
 *  - 64-bit chained jump pointers (opcode64 -> bucket_head[256] -> next_bucket_off64,
 *    and prev_global_off64): every pread() reads the data AND immediately yields the
 *    64-bit offset of the next jump!
 *  - Each committed neuron stores 256-dim Base-3 bitplanes ({0, +-1, +-3, +-9},
 *    4 blocks = 112 bytes), scored directly by qi_b3_dot_block_leaf() (0 MUL / 0 float!).
 *  - Full transactional Quarantine (STAGE -> CERTO commit / ERRADO rollback):
 *    nothing enters .tdb3p until explicitly approved, with zero catastrophic forgetting.
 *  - Supports symbolic [[CALC: ...]] templates so teaching ONE formula generalizes to
 *    arbitrary new numbers via the C11 ALU quarantine!
 */

#ifndef QI_B3_PLASTIC_H
#define QI_B3_PLASTIC_H

#include "qi_base3.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_TDB3P_MAGIC      "QITDB3P\0"
#define QI_TDB3P_VERSION    1u
#define QI_TDB3P_BUCKETS    256u
#define QI_B3P_SIG_DIM      256u /* 4 Base-3 blocks of 64 weights = 112 bytes */
#define QI_B3P_SIG_BLOCKS   (QI_B3P_SIG_DIM / QI_B3_BLOCK_SIZE)

#define QI_B3P_DOM_GENERAL  0u
#define QI_B3P_DOM_ARM64    (1u << 0)
#define QI_B3P_DOM_X86      (1u << 1)
#define QI_B3P_DOM_FORMULA  (1u << 2)

/* Fixed 4 KB Flash header with 256 64-bit bucket jump heads */
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t record_count;
    uint64_t tail_off64;                    /* Next append offset in Flash */
    uint64_t head_global_off64;             /* Latest committed record 64-bit offset */
    uint64_t bucket_head[QI_TDB3P_BUCKETS]; /* O(1) opcode64 & 0xFF -> 64-bit jump head */
    uint8_t  pad[4096 - 8 - 8 - 16 - (QI_TDB3P_BUCKETS * 8)];
} qi_b3p_file_hdr_t;

/*
 * Fixed 3x64-bit register jump triad (24 bytes = 3 CPU 64-bit registers):
 *   reg0 = opcode64          (key / seed)
 *   reg1 = next_bucket_off64 (next 64-bit Flash jump in same bucket, zero len needed!)
 *   reg2 = prev_global_off64 (next 64-bit Flash jump in global chain, zero len needed!)
 */
typedef struct {
    uint64_t opcode64;
    uint64_t next_bucket_off64;
    uint64_t prev_global_off64;
} qi_b3p_jump3_t;

/* On-Flash committed neuron record (read via pread(), chained by 3-register 64-bit jumps) */
typedef struct {
    uint64_t      opcode64;                 /* REG0: 64-bit deterministic seed/key */
    uint64_t      next_bucket_off64;        /* REG1: 64-bit next jump in bucket (stride = 3 regs) */
    uint64_t      prev_global_off64;        /* REG2: 64-bit next jump in global chain */
    qi_b3_block_t sig_blocks[QI_B3P_SIG_BLOCKS]; /* 4x Base-3 blocks (each = 3x64-bit bitplanes + scale) */
    uint32_t      domain_mask;
    uint32_t      flags;
    uint32_t      pattern_len;
    uint32_t      template_len;
} qi_b3p_rec_hdr_t;

/* Open Flash-as-RAM Plastic DB handle (only ~4.5 KB in RAM regardless of DB size!) */
typedef struct {
    int               fd;
    char              path[512];
    char              stage_path[528];
    qi_b3p_file_hdr_t hdr;
    int               has_staged;
} qi_b3p_db_t;

typedef struct {
    int      matched;       /* 0 = MISS, 1 = O(1) opcode64 jump HIT, 2 = Base-3 semantic HIT */
    int      calc_executed; /* >0 if [[CALC: ...]] ran in C11 ALU quarantine */
    float    similarity;    /* Base-3 cosine/dot score */
    uint64_t jump_off64;    /* Exact 64-bit Flash offset where neuron was read */
    uint32_t hops;          /* Number of 64-bit Flash jumps performed */
    char     answer[1024];
} qi_b3p_result_t;

/* Open or create a .tdb3p Flash-as-RAM plastic neural vault */
int  qi_b3p_open(const char *path, qi_b3p_db_t *db);
void qi_b3p_close(qi_b3p_db_t *db);

/* Quarantine lifecycle: STAGE -> COMMIT (CERTO) or ROLLBACK (ERRADO) */
int qi_b3p_stage(qi_b3p_db_t *db,
                 const char *pattern,
                 const char *response_template,
                 uint32_t domain_mask);

int qi_b3p_commit_certa(qi_b3p_db_t *db);
int qi_b3p_rollback_errada(qi_b3p_db_t *db);

/*
 * Query directly in Flash via 64-bit jump pointers + Base-3 0-MUL dot product.
 * Automatically binds extracted variables and runs [[CALC: ...]] in C11 ALU quarantine!
 */
int qi_b3p_query(const qi_b3p_db_t *db, const char *prompt, qi_b3p_result_t *out);

/* Detect ARM64 / x86_64 domain flags from text */
uint32_t qi_b3p_detect_domain(const char *text);

#ifdef __cplusplus
}
#endif

#endif /* QI_B3_PLASTIC_H */
