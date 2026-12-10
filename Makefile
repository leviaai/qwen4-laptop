# qwen4-laptop engine (Linux). There is no Windows build yet: it comes with milestone M9 (see docs/SPEC.md).
CC      ?= gcc
# EXTRA: added to every compile and link (make asan / make tsan set it, with their own build folder)
EXTRA   ?=
BASE    := -std=c11 -O2 -g -Wall -Wextra -Winit-self -Wuninitialized -Wno-unused-parameter -D_GNU_SOURCE -fno-fast-math $(EXTRA)
PLAIN   := $(BASE) -march=x86-64 -mtune=generic
# code that only runs after the CPU check may use AVX2; never AVX-512
V3      := $(BASE) -march=x86-64-v3 -mno-avx512f
LDLIBS  := -lm -lpthread

B := build
# built for plain x86-64: entry point, CPU check, platform layer, scalar reference
PLAIN_SRC := src/main.c src/cpu.c src/platform_linux.c src/kernels_scalar.c
# everything else assumes AVX2 is present
V3_SRC    := src/kernels_avx2.c src/json.c src/loader.c src/model.c src/tokenizer.c src/sampler.c \
             src/experts.c src/ngram.c src/decode.c

PLAIN_OBJ := $(PLAIN_SRC:src/%.c=$(B)/%.o)
V3_OBJ    := $(V3_SRC:src/%.c=$(B)/%.o)
LIB_OBJ   := $(filter-out $(B)/main.o,$(PLAIN_OBJ)) $(V3_OBJ)

all: qwen4

$(B):
	mkdir -p $(B)

$(B)/bench_prompt.h: bench/prompt.txt | $(B)
	python3 -c "import sys,json; print('static const char qw_bench_prompt[] = ' + json.dumps(open(sys.argv[1]).read()) + ';')" $< > $@

$(B)/main.o: $(B)/bench_prompt.h $(B)/version.h

# version string from git, rewritten only when it changes (so main.o rebuilds only then).
# A git archive export has no git history: set QW_VERSION (e.g. QW_VERSION=v0.9.1-linux make release).
$(B)/version.h: FORCE | $(B)
	@v="#define QW_VERSION \"$${QW_VERSION:-$$(git describe --tags --always --dirty 2>/dev/null || echo unknown)}\""; \
	 [ "$$(cat $@ 2>/dev/null)" = "$$v" ] || echo "$$v" > $@
.PHONY: FORCE
FORCE:

$(PLAIN_OBJ): $(B)/%.o: src/%.c src/*.h | $(B)
	$(CC) $(PLAIN) -c $< -o $@

$(V3_OBJ): $(B)/%.o: src/%.c src/*.h | $(B)
	$(CC) $(V3) -c $< -o $@

qwen4: $(PLAIN_OBJ) $(V3_OBJ)
	$(CC) $(EXTRA) -o $@ $^ $(LDLIBS)

$(B)/test_kernels: tests/test_kernels.c $(LIB_OBJ)
	$(CC) $(V3) -o $@ $^ $(LDLIBS)

$(B)/test_units: tests/test_units.c $(LIB_OBJ)
	$(CC) $(V3) -o $@ $^ $(LDLIBS)

$(B)/test_loader: tests/test_loader.c $(LIB_OBJ)
	$(CC) $(V3) -o $@ $^ $(LDLIBS)

# kernel tests, unit tests (no model needed), then the golden layers (skipped without the model)
test: $(B)/test_kernels $(B)/test_units qwen4
	$(B)/test_kernels
	$(B)/test_units
	tests/golden_small.sh

# the model-free tests under sanitizers, each in its own build folder
asan:
	$(MAKE) B=build/asan EXTRA="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined" \
	        build/asan/test_kernels build/asan/test_units
	ASAN_OPTIONS=detect_leaks=0 build/asan/test_kernels
	ASAN_OPTIONS=detect_leaks=0 build/asan/test_units
# setarch -R: gcc's TSan runtime crashes at startup under the high address randomization of newer kernels
tsan:
	$(MAKE) B=build/tsan EXTRA="-fsanitize=thread" build/tsan/test_units
	TSAN_OPTIONS=halt_on_error=1 setarch $$(uname -m) -R build/tsan/test_units

# full-model checks against the llama.cpp dumps in ~/ref (dev box only)
check-full: qwen4 $(B)/refdump
	tools/check_full.sh $(PACKED)

# same checks on a subset (5 prompts, 8 KLD chunks): for iterating, not for gating
check-quick: qwen4 $(B)/refdump
	QUICK=1 tools/check_full.sh $(PACKED)

# loader byte check (M1), slow: reads all 35 GB
check-loader: $(B)/test_loader
	$(B)/test_loader $(PACKED)

LLAMA_DIR ?= $(HOME)/llama.cpp
$(B)/refdump: tools/refdump/refdump.cpp | $(B)
	g++ -O2 -std=c++17 $< -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include -L$(LLAMA_DIR)/build/bin \
	    -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA_DIR)/build/bin -o $@

PACKED ?= $(HOME)/packed

clean:
	rm -rf $(B) qwen4

.PHONY: all test asan tsan check-full check-quick check-loader release clean

$(B)/test_blocks: tests/test_blocks.c $(LIB_OBJ)
	$(CC) $(V3) -o $@ $^ $(LDLIBS)

# release binary: fully static, so it runs on any x86-64 Linux regardless of glibc version
release: $(PLAIN_OBJ) $(V3_OBJ)
	mkdir -p dist
	$(CC) -static -o dist/qwen4-linux-x64 $^ $(LDLIBS)
	strip dist/qwen4-linux-x64
	cp tools/repack.py tools/gguflib.py dist/
	cd dist && sha256sum qwen4-linux-x64 repack.py gguflib.py > SHA256SUMS
