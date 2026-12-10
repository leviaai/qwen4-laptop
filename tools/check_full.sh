#!/usr/bin/env bash
# Full-model correctness check against llama.cpp (dev box only). `make check-full` runs this.
#
# Identical greedy tokens are not a usable criterion for this model: llama.cpp disagrees with its own
# repacked copy (docs/PROGRESS.md). Every check below is therefore measured twice: the engine against
# the llama.cpp reference (default, repacked weights), and llama.cpp with plain weights (--no-repack)
# against the same reference. The second run is the noise floor; the engine must stay within it.
#
#   1. Teacher forcing: feed llama.cpp's greedy continuations of the 20 test prompts (~6k tokens,
#      ~/ref/*/long/gen.i32) one token at a time; count next-token agreement.
#      Pass: engine agreement >= floor agreement - 1 point.
#   2. KL divergence vs llama-perplexity --kl-divergence-base on wikitext-2 test (40 chunks x 512).
#      Floor: llama.cpp itself evaluating one token at a time (-b 512 -ub 1, default weights), which is
#      how both it and the engine generate. The base logits come from llama.cpp's batched (ubatch 512)
#      kernels, and its own single-token path is ~1.5x further from them than its batched path with
#      plain weights (decided 9 Dec, docs/SPEC.md "Correctness testing").
#      Pass: engine mean KLD and 99th-percentile KLD <= 1.10 x floor; same-top% >= floor - 0.5 points.
#   3. Perplexity on the same text. Pass: within 0.5% of llama.cpp's.
#
#   tools/check_full.sh [PACKED]       env: ENGINE_ARGS (e.g. "--ram-budget 8G"), REF (~/ref), ONLY (teacher|kld)
#   QUICK=1 (make check-quick): 5 prompts (~1.5k tokens) and 8 KLD chunks, each against the noise floor of
#   the same subset. For the inner loop only; the full check gates each part and milestone.
#
#   Without llama.cpp (on Windows, or any machine with a copy of the reference): when the floors are already
#   in $REF (floor_teacher.txt, kld/floor*_ub1.log), only the engine and Python run. From Git Bash:
#     QWEN4=./qwen4.exe PYTHON="py -3" THREADS=8 REF=/d/ref tools/check_full.sh /c/path/to/model
set -euo pipefail
cd "$(dirname "$0")/.."
PACKED=${1:-$HOME/packed}
QWEN4=${QWEN4:-./qwen4}
PYTHON=${PYTHON:-python3}
REF=${REF:-$HOME/ref}
MODEL=${MODEL:-$HOME/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin}
THREADS=${THREADS:-16}
KLD=$REF/kld
PROMPTS=(tests/prompts/*.txt tests/prompts_teacher/*.txt)
CHUNKS=40; SUF=""
if [ -n "${QUICK:-}" ]; then
  PROMPTS=(tests/prompts/01_hello.txt tests/prompts/07_code_review.txt tests/prompts/09_chinese.txt tests/prompts/12_german.txt tests/prompts/16_repetitive.txt)
  CHUNKS=8; SUF="_quick"
fi
OUT=${OUT:-$(mktemp -d)}
if [ "$QWEN4" = ./qwen4 ]; then make -s qwen4 build/refdump >/dev/null 2>&1 || make -s qwen4; fi
mkdir -p "$OUT"
echo "results in $OUT"

if [ "${ONLY:-teacher}" = teacher ] || [ -z "${ONLY:-}" ]; then
  # noise floor, computed once per reference
  if [ ! -f "$REF/floor_teacher.txt" ]; then
    for p in tests/prompts/*.txt tests/prompts_teacher/*.txt; do
      n=$(basename "$p" .txt)
      r=$(build/refdump -m "$MODEL" -f "$p" -o "$OUT/floor_$n" --no-tensors --no-repack --teacher "$REF/$n/long/gen.i32" -t "$THREADS" 2>/dev/null)
      echo "$n $r"
    done > "$REF/floor_teacher.txt.tmp"
    mv "$REF/floor_teacher.txt.tmp" "$REF/floor_teacher.txt"
  fi
  for p in "${PROMPTS[@]}"; do
    n=$(basename "$p" .txt)
    r=$("$QWEN4" run -m "$PACKED" -t "$THREADS" --tokens "$REF/$n/long/tokens.i32" --teacher "$REF/$n/long/gen.i32" ${ENGINE_ARGS:-} 2>/dev/null | tr -d '\r' | grep '^teacher:' || echo "teacher: 0/1 agree, 0 near-ties, 1 hard misses (engine failed)")
    echo "$n $r"
  done > "$OUT/engine_teacher.txt"
fi

if [ "${ONLY:-kld}" = kld ] || [ -z "${ONLY:-}" ]; then
  [ -f "$KLD/base.kld" ] || { echo "missing $KLD/base.kld (see docs/PROGRESS.md for the llama-perplexity command)"; exit 1; }
  FLOOR=$KLD/floor${SUF}_ub1.log
  if [ ! -f "$FLOOR" ]; then
    "$LLAMA/llama-perplexity" -m "$MODEL" -c 512 -b 512 -ub 1 --chunks $CHUNKS -t "$THREADS" --kl-divergence-base "$KLD/base.kld" --kl-divergence > "$FLOOR.tmp" 2>&1
    mv "$FLOOR.tmp" "$FLOOR"
  fi
  "$QWEN4" kld -m "$PACKED" -t "$THREADS" --kld-base "$KLD/base.kld" --chunks $CHUNKS ${ENGINE_ARGS:-} 2>/dev/null | tr -d '\r' | grep '^kld:' > "$OUT/engine_kld.txt"
fi

$PYTHON - "$REF" "$OUT" "$KLD" "$SUF" <<'EOF'
import os, re, sys
ref, out, kld, suf = sys.argv[1:5]
fails = []
rows = []

def load_teacher(path):
    d = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r"(\S+) teacher: (\d+)/(\d+) agree, (\d+) near-ties, (\d+) hard", line)
            if m: d[m.group(1)] = tuple(int(x) for x in m.groups()[1:])
    return d

fl, en = load_teacher(f"{ref}/floor_teacher.txt"), load_teacher(f"{out}/engine_teacher.txt")
if en:
    print("teacher forcing (next-token agreement with llama.cpp's greedy continuation)")
    print(f"  {'prompt':18s} {'tokens':>6s} {'llama.cpp plain':>16s} {'engine':>16s}")
    fl = {k: v for k, v in fl.items() if k in en}
    for k in sorted(fl):
        f, e = fl[k], en[k]
        print(f"  {k:18s} {f[1]:6d} {f[0]:7d} ({100*f[0]/f[1]:5.1f}%) {e[0]:7d} ({100*e[0]/max(1,e[1]):5.1f}%)")
    fa, fn = sum(v[0] for v in fl.values()), sum(v[1] for v in fl.values())
    ea, enn = sum(v[0] for v in en.values()), sum(v[1] for v in en.values())
    print(f"  {'TOTAL':18s} {fn:6d} {fa:7d} ({100*fa/fn:5.2f}%) {ea:7d} ({100*ea/enn:5.2f}%)")
    ok = len(en) == len(fl) and 100 * ea / enn >= 100 * fa / fn - 1.0
    rows.append(("teacher agreement", f"{100*ea/enn:.2f}%", f"{100*fa/fn:.2f}%", ">= floor - 1 pt", ok))

ef = f"{out}/engine_kld.txt"
if os.path.exists(ef) and os.path.getsize(ef):
    e = dict(kv.split("=") for kv in open(ef).read().split()[1:])
    e = {k: float(v) for k, v in e.items()}
    flog = open(f"{kld}/floor{suf}_ub1.log").read()
    blog = open(f"{kld}/base.log").read()
    num = lambda pat, s: float(re.search(pat, s).group(1))
    f_mean = num(r"Mean\s+KLD:\s+([0-9.]+)", flog)
    f_p99 = num(r"99\.0%\s+KLD:\s+([0-9.]+)", flog)
    f_top = num(r"Same top p:\s+([0-9.]+)", flog)
    ppl_llama = e["ppl_base"]   # llama.cpp's perplexity on exactly the chunks the engine ran
    rows.append(("mean KLD", f"{e['mean_kld']:.6f}", f"{f_mean:.6f}", "<= 1.10 x floor", e["mean_kld"] <= 1.10 * f_mean))
    rows.append(("99% KLD", f"{e['p99_kld']:.6f}", f"{f_p99:.6f}", "<= 1.10 x floor", e["p99_kld"] <= 1.10 * f_p99))
    rows.append(("same top token", f"{e['same_top']:.2f}%", f"{f_top:.2f}%", ">= floor - 0.5 pt", e["same_top"] >= f_top - 0.5))
    d = 100 * (e["ppl"] / ppl_llama - 1)
    rows.append(("perplexity", f"{e['ppl']:.4f}", f"{ppl_llama:.4f} (llama.cpp)", "within 0.5%", abs(d) <= 0.5))

print()
print("floors: teacher = llama.cpp --no-repack; KLD = llama.cpp single-token (-ub 1)")
print(f"{'check':20s} {'engine':>12s} {'llama.cpp floor':>22s} {'rule':>18s}  result")
for name, ev, fv, rule, ok in rows:
    print(f"{name:20s} {ev:>12s} {fv:>22s} {rule:>18s}  {'PASS' if ok else 'FAIL'}")
allok = bool(rows) and all(r[4] for r in rows)
print("check-full:", "PASS" if allok else "FAIL")
sys.exit(0 if allok else 1)
EOF
