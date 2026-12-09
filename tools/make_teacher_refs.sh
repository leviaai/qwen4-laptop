#!/usr/bin/env bash
# Greedy llama.cpp continuations used by the teacher-forcing check (~/ref/NAME/long/).
# The 20 test prompts get up to 640 tokens; the extra long-answer prompts in tests/prompts_teacher get 1024.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-$HOME/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
REF=${REF:-$HOME/ref}
make -s build/refdump
for p in tests/prompts/*.txt tests/prompts_teacher/*.txt; do
  n=$(basename "$p" .txt)
  case "$p" in tests/prompts_teacher/*) N=1024 ;; *) N=640 ;; esac
  [ -f "$REF/$n/long/gen.i32" ] && continue
  mkdir -p "$REF/$n/long"
  build/refdump -m "$MODEL" -f "$p" -o "$REF/$n/long" -n "$N" -t 16 --no-tensors >/dev/null 2>&1
  echo "$n $(( $(stat -c%s "$REF/$n/long/gen.i32") / 4 ))"
done
