#!/usr/bin/env bash
# Run llama.cpp (through build/refdump) on every test prompt and save the reference data.
#
#   tools/dump_reference.sh [MODEL] [OUT] [N_GEN]
#
# Defaults: the UD-Q4_K_M split in ~/models, output in ~/ref, 256 greedy tokens.
# Also refreshes the small CI subset in tests/golden_small (first 2 layers, 2 prompts).
set -euo pipefail
cd "$(dirname "$0")/.."

MODEL=${1:-$HOME/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
OUT=${2:-$HOME/ref}
NGEN=${3:-256}
THREADS=${THREADS:-16}
LLAMA=${LLAMA:-$HOME/llama.cpp}

if [ ! -x build/refdump ]; then
  g++ -O2 -std=c++17 tools/refdump/refdump.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" \
      -L"$LLAMA/build/bin" -lllama -lggml -lggml-base -Wl,-rpath,"$LLAMA/build/bin" -o build/refdump
fi

mkdir -p "$OUT"
( cd "$LLAMA" && git rev-parse HEAD ) > "$OUT/llama_commit.txt"
sha256sum "$MODEL" > "$OUT/model_sha256.txt" &

for p in tests/prompts/*.txt; do
  name=$(basename "$p" .txt)
  if [ -f "$OUT/$name/gen.i32" ]; then echo "skip $name"; continue; fi
  echo "== $name"
  build/refdump -m "$MODEL" -f "$p" -o "$OUT/$name" -n "$NGEN" -t "$THREADS" 2> "$OUT/$name.log" || {
    echo "FAILED $name (see $OUT/$name.log)"; exit 1; }
  tail -n +1 "$OUT/$name/gen.txt" | head -c 300; echo
done
wait

# CI subset: the first two layers of two short prompts
GS=tests/golden_small
rm -rf "$GS"; mkdir -p "$GS"
for name in 01_hello 20_raw_text; do
  mkdir -p "$GS/$name/tensors"
  cp "$OUT/$name"/{tokens.i32,argmax.i32,gen.i32} "$GS/$name/"
  grep -E '^(model\.input_embed|ple_embd|ple_gate-1|ple_conv_out-1|[a-z_]+-[01](\.[0-9]+)?)\s' "$OUT/$name/tensors.tsv" > "$GS/$name/tensors.tsv" || true
  cut -f7 "$GS/$name/tensors.tsv" | while read -r f; do cp "$OUT/$name/$f" "$GS/$name/$f"; done
done
du -sh "$OUT" "$GS"
