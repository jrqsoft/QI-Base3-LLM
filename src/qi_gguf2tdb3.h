/*
 * QI — Queiroz Intelligence / QI-Base3-LLM (JRQ Soft)
 * qi_gguf2tdb3.h — Zero-Dependency C11 GGUF -> .tdb3 (Base-3 3.5 bpw) Converter
 *
 * Converts real trained GGUF models (Qwen 2.5 0.5B / 1.5B, LLaMA-style) in
 * F32, F16, Q8_0, Q4_K, or Q6_K directly into 4 KB-aligned .tdb3 Base-3 bitplanes
 * ({0, +-1, +-3, +-9}) with embedded binary BPE vocabulary (BCOV).
 *
 * Runs both on Linux CLI and directly inside Android libqi_jni.so (< 30 MiB RAM peak!).
 */

#ifndef QI_GGUF2TDB3_H
#define QI_GGUF2TDB3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*qi_convert_progress_cb)(int percent, const char *stage, void *user_ctx);

/*
 * Convert `gguf_path` to `tdb3_path`.
 * Returns 0 on success, negative error code on failure.
 */
int qi_gguf_to_tdb3(const char *gguf_path,
                    const char *tdb3_path,
                    qi_convert_progress_cb progress_cb,
                    void *user_ctx,
                    char *err_buf,
                    size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif /* QI_GGUF2TDB3_H */
