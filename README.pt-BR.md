# QI-Base3-LLM

> 🇧🇷 **Português (Brasil)** | 🇺🇸 **[English](README.md)**

![QI Base-3 — Everything is three](img/qi-base3-everything-is-three.webp)

**Motor de Inferência LLM em C11 Bare-Metal com Pesos Base-3 (`{0, ±1, ±3, ±9}`), Tabela L1d + `Shift+ADD` (Zero `MUL`, Zero Float no laço quente), Coprocessador Matemático C11 Determinístico e Formato `.tdb3` Flash-as-RAM.**

Criado por **JRQ Soft** como laboratório de baixo nível irmão do [QI (Queiroz Intelligence)](https://github.com/jrqsoft/QI) e do [QI-Assistant-App](https://github.com/jrqsoft/QI-Assistant-App).

---

## O Mundo Gira em Base-3

O binário (`0` e `1`) é ótimo para chavear tomada — mas, quando você olha com olho de engenheiro, **o mundo real é estruturado em trios**:

- **Espaço e movimento:** `X, Y, Z` (e `Roll, Pitch, Yaw`)
- **Cor e luz:** `R, G, B` (e os três cones da retina)
- **Tempo e causalidade:** `Passado, Presente, Futuro`
- **Energia:** `Fase A, Fase B, Fase C` (trifásico)
- **Áudio e mixagem:** `Grave, Médio, Agudo`
- **Lógica de sinal:** `Negativo, Zero, Positivo` — exatamente a raiz dos pesos `{0, ±1, ±3, ±9}` deste motor

Enquanto a indústria empilha ponto flutuante e clusters de GPU para fingir que tudo é contínuo, o **QI-Base3-LLM** volta para o básico que a física já resolveu faz tempo: **três estados, bitplanes alinhados e `Shift+ADD` direto no silício.**

![QI Base-3 — Espaço 3D](img/qi-base3-espaco-3d.webp)

---

## Por que Base-3 em Bitplanes (`.tdb3`)?

Modelos ternários empacotados em base-3 pura (como `TQ1_0`, 5 trits/byte + rotação Hadamard em float) desperdiçam muitos ciclos em CPUs ARM64/x86 desempacotando base-3 e rodando transformadas em ponto flutuante.

O **QI-Base3-LLM** resolve isso com quatro escolhas de engenharia bare-metal:

1. **Pesos Base-3 com Expoente (`{0, ±1, ±3, ±9}`) em 3 Bitplanes de 64 bits (`qi_b3_block_t`):**
   - Cada bloco de **64 pesos** ocupa exatamente **28 bytes** (`p_sign`, `p_m0`, `p_m1` = 3× `uint64_t` + 1 `float scale`) → **3,5 bits/peso** (**~4,6× menor que FP16**).
   - Quantização com refinamento **Lloyd-Max** em 3 passos (mínimos quadrados): atinge **cosine similarity `0.96023`** em pesos Gaussianos (contra `0.89389` do ternário puro `{-1, 0, +1}`), dispensando rotação Hadamard!
2. **Tabela L1d de Ativações (`lut4`) + Acumuladores Fatorados (`s1, s3, s9`) + `Shift+ADD`:**
   - Uma vez por token (compartilhada entre Q/K/V e entre Gate/Up!), o vetor de ativação gera uma tabela `int16_t` de 16 entradas por grupo de 4 pesos que cabe inteira na **cache L1d**.
   - O kernel folha [`qi_b3_dot_block_leaf`](src/qi_base3.c) resolve **64 pesos** com **ZERO instruções `MUL`**, **ZERO ponto flutuante** e **ZERO spill na pilha** — aplicando as potências de 3 uma única vez no fim do bloco via *barrel shifter*:
     ```c
     return r1 + ((r3 << 1) + r3) + ((r9 << 3) + r9);
     ```
3. **Coprocessador Matemático C11 Determinístico ([`qi_math_eval.c`](src/qi_math_eval.c)):**
   - Matemática nunca deve ser "chutada" por rede neural. Expressões como `2 x pi`, `2 elevado a 64`, `seno de 30 graus`, `(3 + 5) * 2^8` ou `0xFF + 1` executam direto na CPU (`__int128` exato + `<math.h>`) em **~28–70 µs** com **0% de alucinação**.
4. **Motor Transformer C11 Completo + Flash-as-RAM (`.tdb3`) + Injetor de Manuais PDF ([`tools/pdf2qi.py`](tools/pdf2qi.py)):**
   - `RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `KV-Cache`, mapeamento `mmap` alinhado a 4 KB, fixação de threads **Top-Down OS-Safe** (nunca ocupa CPU 0/1) e um injetor em streaming que transforma manuais técnicos gigantes (PDF/Markdown) em pacotes JSON/`.tdbl` auditáveis em minutos na CPU.

---

## Auditoria Real no Silício ARM64 (Android NDK Clang `-O3`)

Saída real de `make audit-arm64` em `qi_b3_dot_block_leaf`:

```asm
; Final do bloco de 64 pesos — Base-3 Shift+ADD puro (0 MUL, 0 FLOAT, 0 stack spills!)
add x8, x8, w16, sxtw #1   ; s3 * 3 = s3 + (s3 << 1)
add x9, x9, w14, sxtw #3   ; s9 * 9 = s9 + (s9 << 3)
add x8, x8, w17, sxtw      ; + s1
add x0, x8, x9             ; total do bloco
ret
```

- **MUL / FLOAT no kernel folha:** `0`
- **Stack spills (`[sp`) / chamadas (`bl`):** `0`

---

## Resultados Medidos (`make test` & `make bench`)

| Teste / Benchmark | Resultado Real |
| --- | --- |
| Fidelidade de quantização (65k pesos Gaussianos) | Ternário `{-1,0,+1}`: `0.89389` vs **QI Base-3 `{0,±1,±3,±9}`: `0.96023`** |
| Exatidão GEMV `512×1024` vs FP32 dequantizado | Cosine `1.000000` · Diferença 1T vs 4T: `0.0000000` |
| Latência GEMV `512×1024` (4T) | FP32: `0.814 ms` vs **QI-Base3: `0.370 ms` (2,20× mais rápido)** |
| Transformer `.tdb3` `6L / 512d` (`9.16 MiB`, 4T) | **`62.0 tok/s`** (determinismo `1T == 4T` validado) |
| Transformer `.tdb3` `125M` (`12L / 768d`, `47.80 MiB`, 4T) | **`11.01 tok/s`** (`90.85 ms/tok`) |
| Coprocessador Matemático C11 (`2 elevado a 64`, `2 x pi`, `0xFF + 1`) | **`28–71 µs`** · 16/16 exatos + 9/9 guardas não-matemáticas |

---

## Como Compilar e Rodar

```bash
# Compilar motor CLI e suíte de testes (zero dependências externas)
make

# Rodar todos os testes (fidelidade Base-3, GEMV, Transformer e Coprocessador Matemático)
make test

# Gerar e medir um modelo 125M em formato .tdb3
make bench

# Testar o Coprocessador Matemático C11 direto no terminal
./build/qi-base3 math "2 x pi"
./build/qi-base3 math "2 elevado a 64"
./build/qi-base3 math "0xFF + 1"

# Criar presets maiores (tiny | 125m | 500m | 1.5b) e medir velocidade real
./build/qi-base3 create /tmp/qi_500m.tdb3 500m
./build/qi-base3 bench  /tmp/qi_500m.tdb3 16 4

# Ingerir um manual técnico PDF/Markdown gerando pacote JSON para o QI Assistant
python3 tools/pdf2qi.py manual_arm64.pdf --area "ARM64" --out arm64_pack.json

# Cross-compilar pro Android ARM64 e auditar o assembly bare-metal
make audit-arm64
```

---

## Próximos Passos (Roadmap)

- [x] Formato `.tdb3` em bitplanes Base-3 (`3,5 bpw`) + kernel folha L1d LUT `Shift+ADD` (`0 MUL`, `0 spills` ARM64)
- [x] Motor Transformer C11 completo (`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `KV-Cache`, pool Top-Down)
- [x] Coprocessador Matemático C11 Determinístico (`qi_math_eval`, `__int128` + `<math.h>`)
- [x] Injetor universal de manuais técnicos (`tools/pdf2qi.py` → QI JSON/`.tdbl`)
- [ ] Kernels SIMD vetorizados **ARM64 NEON (`vqtbl1q_u8`)** e **x86 AVX2 (`vpshufb`)** para 4×–8× mais throughput
- [ ] Conversor streaming **`gguf2tdb3`** + tokenizador BPE nativo em C11 para pesos reais treinados
- [ ] Integração como backend nativo opcional no **QI Assistant App (Android)** ao lado do Cofre Flash `.tdbl`

---

## Licença

**PolyForm Noncommercial License 1.0.0** (`SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0`) — veja [LICENSE](LICENSE) e [NOTICE](NOTICE).

- **Uso não comercial gratuito:** você pode usar, testar, estudar, modificar e redistribuir para fins não comerciais (uso pessoal, estudo, pesquisa, hobby, instituições educacionais, governamentais ou sem fins lucrativos), preservando os avisos de [LICENSE](LICENSE) e [NOTICE](NOTICE).
- **Uso comercial:** qualquer uso comercial (produtos/serviços pagos, SaaS, redistribuição comercial ou dispositivos comerciais) requer uma **licença comercial separada da JRQ Soft** — contato: **jrqsoft@gmail.com** ([github.com/jrqsoft](https://github.com/jrqsoft)).
- **Pesos de terceiros:** modelos pré-treinados convertidos pelo usuário (ex.: Qwen, LLaMA) permanecem sujeitos às suas respectivas licenças originais.
