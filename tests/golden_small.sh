#!/usr/bin/env bash
# Golden test on the small reference subset in tests/golden_small (first 2 layers, 2 prompts):
# tokenizer ids, and each block of layers 0-1 run on llama.cpp's own inputs (cosine >= 0.99999,
# same router choices). Needs the packed model; skipped when it is absent (e.g. in CI for now).
#
# On Windows, from Git Bash, after `make windows` (in WSL):
#   QWEN4=./qwen4.exe TEST_BLOCKS=build/win/test_blocks.exe PACKED=... REF=... tests/golden_small.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PACKED=${PACKED:-$HOME/packed}
QWEN4=${QWEN4:-./qwen4}
TEST_BLOCKS=${TEST_BLOCKS:-build/test_blocks}
if [ ! -f "$PACKED/manifest.json" ]; then echo "golden_small: no packed model at $PACKED, skipped"; exit 0; fi
if [ "$QWEN4" = ./qwen4 ]; then make -s build/test_blocks qwen4; fi   # programs given by path are taken as built
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
for d in tests/golden_small/*/; do
  n=$(basename "$d")
  "$QWEN4" tokenize -m "$PACKED" -f "tests/prompts/$n.txt" --out-tokens "$TMP/$n.i32"
  cmp -s "$TMP/$n.i32" "$d/tokens.i32" || { echo "golden_small: $n token ids differ from llama.cpp"; exit 1; }
  "$TEST_BLOCKS" "$PACKED" "$d" 0 1 > "$TMP/$n.log" 2>&1 || { cat "$TMP/$n.log"; echo "golden_small: $n blocks FAIL"; exit 1; }
  echo "golden_small: $n tokens and layers 0-1 ok"
done

# with the full reference on the dev box: tokenizer on all 20 prompts, every block of all 40 layers
REF=${REF:-$HOME/ref}
if [ -d "$REF/01_hello/tensors" ]; then
  for p in tests/prompts/*.txt; do
    n=$(basename "$p" .txt)
    "$QWEN4" tokenize -m "$PACKED" -f "$p" --out-tokens "$TMP/$n.i32"
    cmp -s "$TMP/$n.i32" "$REF/$n/tokens.i32" || { echo "tokenizer: $n differs from llama.cpp"; exit 1; }
  done
  echo "tokenizer: all 20 prompts match llama.cpp"
  "$TEST_BLOCKS" "$PACKED" "$REF/01_hello" > "$TMP/all.log" 2>&1 || { cat "$TMP/all.log"; echo "blocks: FAIL"; exit 1; }
  echo "blocks: all 40 layers match llama.cpp on its own inputs (cosine >= 0.99999, same experts)"
fi
