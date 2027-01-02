# QI-Base3-LLM

> 🇺🇸 **English** | 🇧🇷 **[Português (Brasil)](README.pt-BR.md)**

![QI Base-3 — Everything is three](img/qi-base3-everything-is-three.webp)

**Bare-Metal C11 LLM Inference Engine with Base-3 Weights (`{0, ±1, ±3, ±9}`), L1d Activation LUT + `Shift+ADD` (Zero `MUL`, Zero Float in the hot loop), Deterministic C11 Math Coprocessor, and `.tdb3` Flash-as-RAM format.**

Created by **JRQ Soft** as the low-level sister lab of [QI (Queiroz Intelligence)](https://github.com/jrqsoft/QI) and [QI-Assistant-App](https://github.com/jrqsoft/QI-Assistant-App).

---

## The World Runs on Base-3

Binary (`0` and `1`) is great for flipping a switch — but look closely with an engineer's eye and **the real world runs in threes**:

- **Space & motion:** `X, Y, Z` (and `Roll, Pitch, Yaw`)
- **Color & light:** `R, G, B` (and the three cone types in the human retina)
- **Time & causality:** `Past, Present, Future`
- **Power:** `Phase A, Phase B, Phase C` (three-phase)
- **Audio & mixing:** `Low, Mid, High`
- **Signal logic:** `Negative, Zero, Positive` — the exact root of the `{0, ±1, ±3, ±9}` weights in this engine

While the industry stacks floating-point math and GPU clusters to approximate continuity, **QI-Base3-LLM** goes back to what physics figured out long ago: **three states, aligned bitplanes, and pure `Shift+ADD` straight on silicon.**

---

## Why Base-3 Bitplanes (`.tdb3`)?

Naive packed ternary formats (such as `TQ1_0`, 5 trits/byte + floating-point Hadamard rotations) burn massive CPU cycles unpacking base-3 and running floating-point transforms on mobile ARM64/x86 CPUs.

**QI-Base3-LLM** solves this with four bare-metal engineering choices:

1. **Base-3 Signed Powers (`{0, ±1, ±3, ±9}`) in 3 Aligned 64-Bit Bitplanes (`qi_b3_block_t`):**
   - Each block of **64 weights** takes **28 bytes** (`p_sign`, `p_m0`, `p_m1` = 3× `uint64_t` + 1 `float scale`) → **3.5 bits/weight** (**~4.6× smaller than FP16**).
   - 3-step **Lloyd-Max** least-squares quantization reaches **cosine similarity `0.96023`** on Gaussian weights (vs `0.89389` for pure ternary `{-1, 0, +1}`), eliminating the need for Hadamard rotations.
2. **L1d Activation LUT (`lut4`) + Factored Accumulators (`s1, s3, s9`) + `Shift+ADD`:**
   - Computed once per token (and reused across Q/K/V and Gate/Up!), each 4-weight activation group builds a 16-entry `int16_t` table that fits inside **L1d cache**.
   - The leaf kernel [`qi_b3_dot_block_leaf`](src/qi_base3.c) evaluates **64 weights** with **ZERO `MUL` instructions**, **ZERO floating-point operations**, and **ZERO stack spills**, applying powers of 3 once at block end via the barrel shifter:
     ```c
     return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
     ```
3. **Deterministic C11 Engineering Math Coprocessor ([`qi_math_eval.c`](src/qi_math_eval.c)):**
   - Pure math should never be guessed by a neural network. Expressions like `2 x pi`, `2^64`, `seno de 30 graus`, `(3 + 5) * 2^8`, or `0xFF + 1` execute directly on CPU hardware (`__int128` exact powers + `<math.h>`) in **~28–70 µs** with **0% hallucination**.
4. **Full C11 Transformer + Flash-as-RAM (`.tdb3`) + Universal Manual Injector ([`tools/pdf2qi.py`](tools/pdf2qi.py)):**
   - `RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `KV-Cache`, 4 KB-aligned `mmap`, **Top-Down OS-Safe thread pinning** (never touches CPU 0/1), and a streaming PDF/Markdown manual ingestor for turning massive technical manuals (e.g. ARM64 Cortex reference PDFs) into verifiable `.json` / `.tdbl` knowledge packs in minutes on CPU.

---

## Real ARM64 Silicon Disassembly Audit (Android NDK Clang `-O3`)

Real output from `make audit-arm64` on `qi_b3_dot_block_leaf`:

```asm
; End of 64-weight block — pure Base-3 Shift+ADD (0 MUL, 0 FLOAT, 0 stack spills!)
add x8, x8, w16, sxtw #1   ; s3 * 3 = s3 + (s3 << 1)
add x9, x9, w14, sxtw #3   ; s9 * 9 = s9 + (s9 << 3)
add x8, x8, w17, sxtw      ; + s1
add x0, x8, x9             ; final block sum
ret
```

- **MUL / FLOAT instructions in leaf kernel:** `0`
- **Stack spills (`[sp`) / calls (`bl`):** `0`

---

## Measured Benchmarks (`make test` & `make bench`)

| Test / Benchmark | Measured Result |
| --- | --- |
| Quantization fidelity (65k Gaussian weights) | Pure ternary `{-1,0,+1}`: `0.89389` vs **QI Base-3 `{0,±1,±3,±9}`: `0.96023`** |
| GEMV `512×1024` accuracy vs FP32 reference | Cosine `1.000000` · 1T vs 4T max diff: `0.0000000` |
| GEMV `512×1024` latency (4 threads) | FP32: `0.814 ms` vs **QI-Base3: `0.370 ms` (2.20× faster)** |
| Transformer `.tdb3` `6L / 512d` (`9.16 MiB`, 4T) | **`62.0 tok/s`** (`1T == 4T` deterministic) |
| Transformer `.tdb3` `125M` (`12L / 768d`, `47.80 MiB`, 4T) | **`11.01 tok/s`** (`90.85 ms/tok`) |
| C11 Math Coprocessor (`2 elevado a 64`, `2 x pi`, `0xFF + 1`) | **`28–71 µs`** · 16/16 exact + 9/9 non-math guards |

---

## Build & Run

```bash
# Build CLI engine and test suite (zero external dependencies)
make

# Run all unit tests (Base-3 fidelity, GEMV, Transformer, Math Coprocessor)
make test

# Create and benchmark a 125M .tdb3 model
make bench

# Test the deterministic C11 Math Coprocessor directly
./build/qi-base3 math "2 x pi"
./build/qi-base3 math "2 elevado a 64"
./build/qi-base3 math "0xFF + 1"

# Create larger presets (tiny | 125m | 500m | 1.5b) and benchmark
./build/qi-base3 create /tmp/qi_500m.tdb3 500m
./build/qi-base3 bench  /tmp/qi_500m.tdb3 16 4

# Ingest a technical PDF/Markdown manual into a QI Assistant JSON pack
python3 tools/pdf2qi.py manual_arm64.pdf --area "ARM64" --out arm64_pack.json

# Cross-compile for Android ARM64 and audit bare-metal disassembly
make audit-arm64
```

---

## Roadmap

- [x] `.tdb3` Base-3 bitplane format (`3.5 bpw`) + L1d LUT `Shift+ADD` leaf kernel (`0 MUL`, `0 spills` ARM64)
- [x] Complete C11 Transformer forward pass (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `KV-Cache`, top-down pinned pool)
- [x] Deterministic C11 Engineering Math Coprocessor (`qi_math_eval`, `__int128` + `<math.h>`)
- [x] Universal technical manual injector (`tools/pdf2qi.py` → QI JSON/`.tdbl`)
- [ ] Vectorized SIMD kernels: **ARM64 NEON (`vqtbl1q_u8`)** and **x86 AVX2 (`vpshufb`)** for 4×–8× higher throughput
- [ ] Streaming **`gguf2tdb3`** converter + native C11 BPE tokenizer for real pretrained weights
- [ ] Direct integration as a native backend inside **QI Assistant App (Android)** alongside the `.tdbl` Flash Vault

---

## License

**PolyForm Noncommercial License 1.0.0** (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`) — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- **Noncommercial use (free):** You may use, test, study, modify, and redistribute this software for noncommercial purposes (personal use, study, research, hobby projects, educational, governmental, or nonprofit institutions), preserving the notices in [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Commercial licensing:** Any commercial use (commercial products, SaaS, commercial redistribution, or commercial devices) requires a **separate commercial license from JRQ Soft** — contact: **jrqsoft@gmail.com** ([github.com/jrqsoft](https://github.com/jrqsoft)).
- **Third-party weights:** Pretrained weights converted by the user (e.g., Qwen, LLaMA) remain subject to their respective upstream licenses.
