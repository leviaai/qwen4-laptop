#!/usr/bin/env bash
# One-time llama.cpp measurements that the checks compare against (run after tools/make_teacher_refs.sh):
#   ~/ref/floor_teacher.txt   llama.cpp --no-repack teacher-forced on the reference continuations
#   ~/ref/kld/floor_quick_ub1.log  llama.cpp single-token (-ub 1) KLD on the first 8 chunks
#   (the full 40-chunk floor, floor_ub1.log, is made by tools/check_full.sh on first use)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-$HOME/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
REF=${REF:-$HOME/ref}
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin}
if [ ! -f "$REF/kld/floor_quick_ub1.log" ]; then
  "$LLAMA/llama-perplexity" -m "$MODEL" -c 512 -b 512 -ub 1 --chunks 8 -t 16 --kl-divergence-base "$REF/kld/base.kld" --kl-divergence > "$REF/kld/floor_quick_ub1.log.tmp" 2>&1
  mv "$REF/kld/floor_quick_ub1.log.tmp" "$REF/kld/floor_quick_ub1.log"
fi
if [ ! -f "$REF/floor_teacher.txt" ]; then
  for p in tests/prompts/*.txt tests/prompts_teacher/*.txt; do
    n=$(basename "$p" .txt)
    r=$(build/refdump -m "$MODEL" -f "$p" -o /tmp/qw_floor --no-tensors --no-repack --teacher "$REF/$n/long/gen.i32" -t 16 2>/dev/null)
    echo "$n $r"
  done > "$REF/floor_teacher.txt.tmp"
  mv "$REF/floor_teacher.txt.tmp" "$REF/floor_teacher.txt"
fi
cat "$REF/floor_teacher.txt"
