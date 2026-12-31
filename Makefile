CC      ?= cc
CFLAGS  ?= -std=c11 -D_GNU_SOURCE -O3 -fomit-frame-pointer -Wall -Wextra -Werror -pthread
LDFLAGS ?= -pthread -lm

BUILD_DIR := build
NDK_BIN   ?= /opt/android-sdk/ndk/28.2.13676358/toolchains/llvm/prebuilt/linux-x86_64/bin
NDK_CC    ?= $(NDK_BIN)/aarch64-linux-android30-clang
OBJDUMP   ?= $(NDK_BIN)/llvm-objdump

.PHONY: all test bench android-arm64 audit-arm64 clean

all: $(BUILD_DIR)/qi-base3 $(BUILD_DIR)/qi_base3_test

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/qi_base3.o: src/qi_base3.c src/qi_base3.h src/qi_bare_metal.h src/bare_metal_regs.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_base3.c -o $@

$(BUILD_DIR)/qi_math_eval.o: src/qi_math_eval.c src/qi_math_eval.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_math_eval.c -o $@

$(BUILD_DIR)/qi_kb.o: src/qi_kb.c src/qi_kb.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_kb.c -o $@

$(BUILD_DIR)/qi_formula.o: src/qi_formula.c src/qi_formula.h src/qi_math_eval.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_formula.c -o $@

$(BUILD_DIR)/qi_b3_plastic.o: src/qi_b3_plastic.c src/qi_b3_plastic.h src/qi_base3.h src/qi_formula.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_b3_plastic.c -o $@

$(BUILD_DIR)/qi_bpe.o: src/qi_bpe.c src/qi_bpe.h src/qi_base3.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_bpe.c -o $@

$(BUILD_DIR)/qi_gguf2tdb3.o: src/qi_gguf2tdb3.c src/qi_gguf2tdb3.h src/qi_base3.h src/qi_bpe.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_gguf2tdb3.c -o $@

$(BUILD_DIR)/qi_cpu_sim.o: src/qi_cpu_sim.c src/qi_cpu_sim.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_cpu_sim.c -o $@

$(BUILD_DIR)/qi_c_vm.o: src/qi_c_vm.c src/qi_c_vm.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) -c src/qi_c_vm.c -o $@

CORE_OBJS := $(BUILD_DIR)/qi_base3.o $(BUILD_DIR)/qi_math_eval.o $(BUILD_DIR)/qi_kb.o $(BUILD_DIR)/qi_formula.o $(BUILD_DIR)/qi_b3_plastic.o $(BUILD_DIR)/qi_bpe.o $(BUILD_DIR)/qi_gguf2tdb3.o $(BUILD_DIR)/qi_cpu_sim.o $(BUILD_DIR)/qi_c_vm.o

$(BUILD_DIR)/qi-base3: $(CORE_OBJS) tools/qi_base3_cli.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CORE_OBJS) tools/qi_base3_cli.c -o $@ $(LDFLAGS)

$(BUILD_DIR)/qi_base3_test: $(CORE_OBJS) tests/qi_base3_test.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CORE_OBJS) tests/qi_base3_test.c -o $@ $(LDFLAGS)

test: $(BUILD_DIR)/qi_base3_test
	./$(BUILD_DIR)/qi_base3_test

bench: $(BUILD_DIR)/qi-base3
	./$(BUILD_DIR)/qi-base3 create /tmp/qi_b3_125m.tdb3 125m
	./$(BUILD_DIR)/qi-base3 bench /tmp/qi_b3_125m.tdb3 20 4
	@rm -f /tmp/qi_b3_125m.tdb3

android-arm64: | $(BUILD_DIR)
	$(NDK_CC) -std=c11 -D_GNU_SOURCE -O3 -march=armv8.2-a+dotprod -fomit-frame-pointer \
		-Wall -Wextra -Werror src/qi_base3.c src/qi_math_eval.c src/qi_kb.c src/qi_formula.c src/qi_b3_plastic.c src/qi_bpe.c src/qi_gguf2tdb3.c src/qi_cpu_sim.c src/qi_c_vm.c tools/qi_base3_cli.c -o $(BUILD_DIR)/qi-base3-arm64 -lm

audit-arm64: android-arm64
	@echo "=== ARM64 Disassembly Audit: qi_b3_dot_block_leaf ==="
	@$(OBJDUMP) -d --disassemble-symbols=qi_b3_dot_block_leaf $(BUILD_DIR)/qi-base3-arm64
	@MULS=$$($(OBJDUMP) -d --disassemble-symbols=qi_b3_dot_block_leaf $(BUILD_DIR)/qi-base3-arm64 | grep -E '\b(mul|madd|msub|fmul|fadd|fsub|fdiv)\b' | wc -l); \
	SPILLS=$$($(OBJDUMP) -d --disassemble-symbols=qi_b3_dot_block_leaf $(BUILD_DIR)/qi-base3-arm64 | grep -E '(\[sp|\bbl\b)' | wc -l); \
	echo "MUL/FLOAT count: $$MULS | Stack spills/calls: $$SPILLS"; \
	test "$$MULS" -eq 0 && test "$$SPILLS" -eq 0

clean:
	rm -rf $(BUILD_DIR)
