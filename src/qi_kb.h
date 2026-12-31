/*
 * QI-Base3-LLM (JRQ Soft)
 * qi_kb.h — C11 Zero-Dependency Technical Manual Knowledge Engine
 *           with Hardware-Domain Isolation (ARM64 vs x86_64 Anti-Mixup Guard)
 */

#ifndef QI_KB_H
#define QI_KB_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QI_DOM_NONE  0u
#define QI_DOM_ARM64 (1u << 0)
#define QI_DOM_X86   (1u << 1)

#define QI_KB_MAX_WORDS 64u

typedef struct {
    char     *id;
    char     *area;
    char     *subarea;
    char     *pergunta;
    char     *resposta;
    uint64_t  seq_hash;
    uint64_t  word_hashes[QI_KB_MAX_WORDS];
    uint32_t  word_count;
    uint32_t  domain_mask; /* QI_DOM_ARM64 | QI_DOM_X86 */
} qi_kb_entry_t;

typedef struct {
    qi_kb_entry_t *entries;
    size_t         count;
    size_t         cap;
} qi_kb_t;

typedef struct {
    const qi_kb_entry_t *entry;
    uint32_t             score;
    uint32_t             matched_words;
    uint32_t             domain_mask;
} qi_kb_hit_t;

void qi_kb_init(qi_kb_t *kb);
void qi_kb_free(qi_kb_t *kb);

/* Load all certified records from a QI JSON manual pack into `kb`. Returns count added or < 0. */
int qi_kb_load_json(qi_kb_t *kb, const char *json_path);

/* Detect explicit hardware domains mentioned in text (QI_DOM_ARM64 / QI_DOM_X86). */
uint32_t qi_kb_detect_domain(const char *text);

/*
 * Query `kb` with strict domain isolation:
 *  - If query targets only ARM64 -> never returns pure x86_64 records (0% mixup!)
 *  - If query targets only x86_64 -> never returns pure ARM64 records (0% mixup!)
 *  - If query compares BOTH ARM64 and x86_64 -> returns best hit from each domain!
 * Returns number of hits filled in `out_hits` (0..max_hits).
 */
size_t qi_kb_query(const qi_kb_t *kb,
                   const char *query,
                   qi_kb_hit_t *out_hits,
                   size_t max_hits);

#ifdef __cplusplus
}
#endif

#endif /* QI_KB_H */
