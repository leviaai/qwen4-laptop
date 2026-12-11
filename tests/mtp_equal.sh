#!/usr/bin/env bash
# MTP on must give exactly the same tokens as MTP off (greedy and sampled), for several prompt kinds.
#   tests/mtp_equal.sh [MODEL_DIR] [N_TOKENS]
set -euo pipefail
MODEL=${1:-$HOME/packed}
N=${2:-96}
REF=${REF:-$HOME/ref}
QWEN4=${QWEN4:-./qwen4}   # QWEN4=./qwen4.exe on Windows
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
fail=0
run() {   # name sampler-args
  local name=$1; shift
  # MTP is on by default: the reference run must turn it off explicitly
  "$QWEN4" run -m "$MODEL" --tokens "$REF/$name/tokens.i32" -n "$N" --no-stream "$@" --no-mtp --out-tokens "$TMP/off.i32" 2>/dev/null
  "$QWEN4" run -m "$MODEL" --tokens "$REF/$name/tokens.i32" -n "$N" --no-stream "$@" --mtp-max 3 --out-tokens "$TMP/on.i32" 2>"$TMP/on.log"
  local acc; acc=$(grep -o "MTP accept [0-9]*% ([0-9.]* tok/pass)" "$TMP/on.log" || echo "MTP ?")
  if cmp -s "$TMP/off.i32" "$TMP/on.i32"; then
    printf '  %-16s %-22s identical (%d tokens)  %s\n' "$name" "$*" $(( $(stat -c %s "$TMP/on.i32") / 4 )) "$acc"
  else
    printf '  %-16s %-22s DIFFERENT  %s\n' "$name" "$*" "$acc"; fail=1
  fi
}
echo "MTP on vs off"
for p in ${PROMPTS:-01_hello 06_code_write 09_chinese 16_repetitive 18_story}; do run $p --greedy; done
run 04_explain --temp 0.7 --seed 7
run 15_document --temp 1.0 --top-k 40 --seed 3
[ $fail = 0 ] && echo "mtp_equal: PASS" || { echo "mtp_equal: FAIL"; exit 1; }
