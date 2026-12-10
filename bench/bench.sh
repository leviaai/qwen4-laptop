#!/usr/bin/env bash
# Benchmark the engine (and llama.cpp on the same machine) and append one row per run to
# bench/results.csv, the only place speed claims come from.
#
#   bench/bench.sh [engine|llama|both] [RAM_CAPS...]
#
#   RAM_CAPS: e.g. 8G 16G (engine only; "none" = no budget). Default: 8G 16G.
#   env: PACKED (~/packed), GGUF (llama.cpp model), THREADS (physical cores), IO_LIMIT (e.g. 500M),
#        MACHINE (label, default hostname), DISK (label), CPUSET (e.g. 0-3, uses taskset; on Windows a
#        hex affinity mask, e.g. F = the first 4 logical CPUs, set through PowerShell),
#        QWEN4 (engine binary, default ./qwen4, built first; e.g. ./qwen4.exe from Git Bash on Windows),
#        ENGINE_ARGS (extra qwen4 flags, e.g. --mtp), NOTE (free text for the notes column),
#        WARM=1 (allow the warm start; by default runs are cold: --no-warm),
#        LLAMA_ARGS (extra llama-bench flags, e.g. "-r 1": one repetition instead of five),
#        PYTHON (default python3; "py -3" on Windows)
#
# Memory bandwidth cannot be throttled and llama.cpp has no RAM budget, so llama.cpp rows are
# "none" (unlimited) unless run on a real machine with that much RAM.
set -euo pipefail
cd "$(dirname "$0")/.."
WHAT=${1:-both}; shift || true
CAPS=("$@"); [ ${#CAPS[@]} -gt 0 ] || CAPS=(8G 16G)
PACKED=${PACKED:-$HOME/packed}
GGUF=${GGUF:-$HOME/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
LLAMA=${LLAMA:-$HOME/llama.cpp/build/bin}
QWEN4=${QWEN4:-./qwen4}
WIN=0; case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WIN=1 ;; esac
if command -v lscpu >/dev/null; then
  THREADS=${THREADS:-$(lscpu -p=core,socket | grep -v "^#" | sort -u | wc -l)}   # physical cores, like the engine
  CPU=$(lscpu | sed -n 's/^Model name:\s*//p' | head -1)
else   # Git Bash: no lscpu; give THREADS (physical cores) yourself
  THREADS=${THREADS:?set THREADS to the number of physical cores}
  CPU=$(sed -n 's/^model name\s*:\s*//p' /proc/cpuinfo | head -1)
fi
MACHINE=${MACHINE:-$(hostname)}
DISK=${DISK:-$(findmnt -no SOURCE -T "$PACKED" 2>/dev/null | head -1 | tr -d "\n" || echo unknown)}
# results.csv itself is not "dirty": bench appends to it between rows
COMMIT=$(git rev-parse --short HEAD)$(git diff --quiet -- . ":(exclude)bench/results.csv" || echo -dirty)
OUT=bench/results.csv
PIN=()
if [ -n "${CPUSET:-}" ]; then
  if [ "$WIN" = 1 ]; then   # start, then set the process's affinity: its worker threads start later
    AFF=$(mktemp --suffix=.ps1); trap 'rm -f "$AFF"' EXIT
    cat > "$AFF" <<'PS'
$m = [Convert]::ToInt64($args[0], 16); $exe = $args[1]
$q = $args[2..($args.Count - 1)] | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
$p = Start-Process -FilePath $exe -ArgumentList $q -NoNewWindow -PassThru
$p.ProcessorAffinity = [IntPtr]$m; $p.WaitForExit(); exit $p.ExitCode
PS
    PIN=(powershell -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$AFF")" "$CPUSET")
  else PIN=(taskset -c "$CPUSET"); fi
fi
HDR="date,commit,machine,cpu,threads,ram_cap,io_limit,disk,engine,prompt_tps,gen_tps,ttft_s,peak_rss_gb,ssd_mb_per_tok,expert_hit,mtp_accept,sustained_tps,notes"
[ -f "$OUT" ] || echo "$HDR" > "$OUT"

row() { echo "$(date -u +%Y-%m-%dT%H:%M:%SZ),$COMMIT,$MACHINE,\"$CPU\",$THREADS,$1,${IO_LIMIT:-none},\"$DISK\",$2" | tee -a "$OUT"; }

if [ "$WHAT" = engine ] || [ "$WHAT" = both ]; then
  [ "$QWEN4" = ./qwen4 ] && make -s qwen4
  for cap in "${CAPS[@]}"; do
    args=(-m "$PACKED" -t "$THREADS")
    [ "$cap" != none ] && args+=(--ram-budget "$cap")
    [ -n "${IO_LIMIT:-}" ] && args+=(--io-limit "$IO_LIMIT")
    [ "${WARM:-0}" = 1 ] || args+=(--no-warm)
    args+=(--no-tune)   # rows measure the settings given here, not what tune.json picked
    # shellcheck disable=SC2206
    [ -n "${ENGINE_ARGS:-}" ] && args+=($ENGINE_ARGS)
    r=$("${PIN[@]}" "$QWEN4" bench "${args[@]}" | tail -1)
    get() { echo "$r" | tr ' ' '\n' | sed -n "s/^$1=//p"; }
    mtp=$(get mtp_accept); [ "$mtp" = 0.000 ] && mtp=
    notes="${ENGINE_ARGS:-}${mtp:+ tok/pass=$(get tok_per_pass)}"
    [ "$(get prefetch_useful)" != 0.000 ] && notes="$notes prefetch_useful=$(get prefetch_useful)"
    notes="$notes prompt_ssd_mb/tok=$(get prompt_ssd_mb_per_tok)${NOTE:+ $NOTE}"
    row "$cap" "qwen4,$(get prompt_tps),$(get gen_tps),$(get ttft_s),$(get peak_rss_gb),$(get ssd_mb_per_tok),$(get expert_hit),$mtp,,\"${notes# }\""
  done
fi

if [ "$WHAT" = llama ] || [ "$WHAT" = both ]; then
  # llama-bench: pp512 and tg256, CPU only, same thread count
  # shellcheck disable=SC2086
  j=$("${PIN[@]}" "$LLAMA/llama-bench" -m "$GGUF" -p 512 -n 256 -t "$THREADS" ${LLAMA_ARGS:-} -o json 2>/dev/null)
  pp=$(echo "$j" | ${PYTHON:-python3} -c 'import json,sys; d=json.load(sys.stdin); print(next(round(x["avg_ts"],2) for x in d if x["n_prompt"]>0))')
  tg=$(echo "$j" | ${PYTHON:-python3} -c 'import json,sys; d=json.load(sys.stdin); print(next(round(x["avg_ts"],2) for x in d if x["n_gen"]>0))')
  build=$(echo "$j" | ${PYTHON:-python3} -c 'import json,sys; print(json.load(sys.stdin)[0]["build_commit"])')
  row none "llama.cpp,$pp,$tg,,,,,,,llama.cpp $build"
fi
