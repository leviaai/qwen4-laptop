# Speed plan after v0.10.0-rc3

Written 11 Dec 2026 on branch `perf-rc4` (made from `windows-port` at 965b16d). It merges two outside
prompts with a check of every item against the code and docs/PROGRESS.md. It refines step 6 of
docs/PLAN.md. Read CLAUDE.md and docs/PROGRESS.md first. Work the steps in order: each one ends with the
gate below and its own commit.

## Update after the night of 13 Dec (details: PROGRESS.md)

- **Done, measured:** expert cache policy from recorded traces (faster count decay, prompt misses fill an
  empty cache): 8G 6.07 -> 6.64 tok/s, 6G 4.65 -> 4.76, 5.5G 4.19 -> 4.25 (bench, cold). Not in the
  steps below; the simulator shows more room (Belady 136 vs 197.5 MB/token at 6G).
- **Done, no measurable gain (bit-identical, kept):** step 3's one-sweep DeltaNet step (the -10 to -15 ms
  estimate was wrong: ~1 ms per pass) and step 4's `qw_matmul_multi` and pool cache lines.
- **Step 4's premise is wrong:** the hc mixer is RAM-bandwidth-bound (2 x 2.2 MB of Q8_0 per call, ~360 MB
  per pass), not barrier-bound. Fewer barriers cannot remove its ~16-20 ms per pass.
- **Step 2's ring 48 -> 28 is unsafe as written** (verify passes can pin up to 8T experts in the ring with
  a small cache); size the ring from the slots per layer instead.
- Draft copy on/off at 6G: no difference. Main thread on the P cores: no gain.

## Where speed stands, and the goal

On the test laptop (i5-1335U, 8 GB budget, MTP 3, bench prompt):

| Situation | Now |
|---|---|
| Bench, 8G | 6.0-6.3 tok/s |
| Bench, 10G | 6.7 tok/s |
| Chat, 8G | 4.3-5.5 tok/s |
| Real use (~5 GB automatic budget, browser open) | ~3 tok/s |
| Prompt, 494 tokens | 17-18 tok/s, ~28 s to the first token |

**Where one pass goes** (336 ms per pass, ~2 tokens per pass, PROGRESS.md "Overnight speed work"): SSD wait
~106 ms, output matrix ~60 (drafts plus verify), DeltaNet 64 (input projection 35), experts in RAM 55,
attention 20, hc mixers 19. The SSD (~1.35 GB/s at any queue depth) and RAM (~23 GB/s) are both near
their limits.

**10 tok/s at 8 GB on this laptop is not reachable with this plan.** Done one after the other, SSD and RAM
work give about 6 tok/s; perfectly overlapped, about 10. The oracle test (perfect prefetch guesses a whole
layer early) reached only 7.0-7.1 tok/s. What could reach or approach 10:
1. Fewer bytes per token: experts re-quantized to ~3 bits (~25% less SSD and RAM traffic). That changes
   the model and breaks the spec's rule of matching llama.cpp on the same GGUF: an owner decision, with
   its own quality bar.
2. More RAM for the cache (the biggest lever in real use, limited by what is free).
3. A faster machine: with a ~3 GB/s SSD (the server box: 14 tok/s at 8G), 10 tok/s is realistic.

## Expected result (estimates from the profile, not measurements)

| Situation | Now | After steps 1-6 | With step 7 at best |
|---|---|---|---|
| Bench, 8G | 6.0-6.3 | 6.8-7.6 | ~8.2 |
| Bench, 10G | 6.7 | 7.5-8.3 | ~8.8 |
| Chat, 8G | 4.3-5.5 | 5.0-6.3 | ~6.8 |
| Real use, ~5 GB budget | ~3 | 3.5-4 | ~4.3 |
| Prompt (494 tokens) | 17-18 tok/s, ~28 s | 28-38 tok/s, ~13-18 s | same |

Nothing counts as a speedup without rows in bench/results.csv.

## Time

Working days for a Claude session on the laptop, including check-full runs (~1 h each) and benchmark
pairs (the laptop idle, screen on):

| Step | Days |
|---|---|
| 0 Quick fixes | done (see below) |
| 1 Baseline, kernel benchmark, your three items | 1.5 |
| 2 RAM for the cache | 2 |
| 3 Kernels with identical output | 3-4 |
| 4 Fewer barriers | 2-3 |
| 5 Prompt speed (VNNI, tiled matmul) | 6-8 |
| 6 SSD and repack | 3 |
| 7 Token-0 wavefront (optional) | 5-8 |

About 18-22 working days for steps 1-6, or 4-5 calendar weeks around the owner's use of the laptop; step 7
adds 1-1.5 weeks.

## How each step is checked (the gate)

- Build and model-free tests through WSL, then `wsl --shutdown` before any benchmark:
  `make test` (kernels + units), `make asan`, `make tsan`, `make windows` and the two Windows test
  programs, `python3 tools/test_repack.py`. Zero new compiler warnings.
- Model checks with `qwen4.exe` from Git Bash: `tests/golden_small.sh` (tokenizer on 20 prompts, 40 layers
  vs llama.cpp) and `tests/mtp_equal.sh` (now really compares MTP off with MTP on; `QWEN4=./qwen4.exe
  REF=/d/qwen4-ref/x/ref tests/mtp_equal.sh "$LOCALAPPDATA/qwen4/model"`, ~10 min).
- Every new kernel has a scalar twin and a test; every bug fix has a test that failed on the old code.
- Bit-identical work is checked with `memcmp` against `dot` and by mtp_equal. Anything that changes the
  order of floating-point sums runs only on prompt batches (`T >= QW_STREAM_MIN_T`) and needs check-full.
- check-full (~55-90 min, the HANDOFF command) after step 5 and once at the end. `QUICK=1` after each
  step that touches arithmetic.
- Benchmarks: `bench/bench.sh` at 8G and 10G (16G is above this laptop's free RAM: measured 0.43 tok/s
  from paging, so 16G rows mean nothing here), plus `8G --io-limit 1G` for slow disks, and a ~5.5G row for
  real use. Cold runs, alternated pairs (old exe / new exe), committed first, screen kept on, owner not
  using the laptop. Keep a heuristic change only if the pairs show a real win.

## Step 0: quick fixes (done, commit "Quick fixes ...")

- Expert cache: the slot memory pointer is no longer lost; close frees everything (memory, slots, maps,
  pin lists, locks, I/O threads' array). New `qw_mutex_free` / `qw_cond_free` on Linux and Windows.
  Test: allocated bytes return to the start after close (failed before: 462848 bytes left).
- Expert stats are read and reset under the lock (TSan reported a race with the I/O threads; new test with
  a reader thread).
- The pinned list has a bounds check (it cannot overflow today: batches of 8+ tokens stream instead).
- The MoE work area lives in the context instead of a static (two contexts no longer share it).
- Loader: a failed load gives back what it loaded; the MTP draft copy (286 MB) is freed with the model.
- Prompt batches other than the last skip the output matrix (prompts over 512 tokens: ~25 ms per batch).
- Ctrl-C while a long prompt is read stops between 512-token batches. In chat the part read so far stays
  in the conversation and the next turn closes it like a stopped answer; `/reset` clears it. A prompt of
  one batch still runs to its end (a forward cannot stop midway: see step 1).
- `run` no longer prints `<|im_end|>` after its answer (still counted and saved with `--out-tokens`).
- `tests/mtp_equal.sh`: takes `QWEN4=`, and its "off" run passes `--no-mtp` (MTP is on by default since
  the tuner, so it had been comparing MTP on with MTP on).
- The dump path's argmax list is freed after writing.

## Step 1: baseline, kernel benchmark, the owner's three items

1. **Baseline rows** for the step-0 commit: 8G, 10G, 8G `--io-limit 1G`, ~5.5G, cold, pairs.
2. **`make bench-kernels`** (`tests/bench_kernels.c`, Linux and .exe): times `dot`, `dotn`, `dot_rows`
   for Q8_0, IQ4_NL, Q4_K, Q5_K, Q6_K, IQ4_XS, F16, F32, plus `quantize_q8_0/_K`, the DeltaNet step and the
   draft `top1` at the model's shapes (cols 2048/512/8192; rows 512/2048/12288/248320; state 128). Run on
   the laptop: it has AVX-VNNI. Every kernel step below reports before/after from it.
3. **doctor checks its own plan.** Not a 5-line fix: the engine's fixed part (backbone in RAM, context
   buffers, the 286 MB draft copy, the 48-slot ring, n-gram cache, margins, minimum cache) is only known
   after allocating. Add one function that computes it from the manifest and the context parameters
   without allocating; `engine_open` and doctor both use it, and a unit test checks it against
   `qw_allocated_bytes()` on the fake model. doctor then prints the budget the engine will really use and
   warns when free RAM is below it. (Today chat does not refuse with an automatic budget; it raises the
   budget and warns. Only an explicit `--ram-budget` refuses.)
4. **MTP off on slow disks.** The tuner already measures MTP on against off on the first run. Save doctor's
   and the tuner's disk speed in tune.json; when nothing was measured (`--no-tune`, `QWEN4_NO_TUNE`), turn
   MTP off below a cutoff. **Owner decision: the cutoff.** Recommended 1.0 GB/s: this laptop reads
   1.2-1.3 GB/s and MTP is faster here (5.22 off against 5.5-5.76 tok/s at 8G); the -17 to -31% came from
   a 16-core server throttled to 1 GB/s. A 1.5 GB/s cutoff would slow this laptop down.
5. **Ctrl-C inside one long batch** (optional): stop between layers and reset the conversation (DeltaNet
   state cannot be rolled back without a per-turn snapshot of tens of MB).

## Step 2: RAM for the expert cache (bit-identical)

Worth ~5 ms per pass at 8G, and +10-20% at a ~5 GB budget (where the cache is ~1.5 GB).
- **512-token batch buffers** (`qw_ctx_new`, checked sizes): `mtp_in` 67 MB, `moe_out` 33.5 MB, `big`
  25 MB, five [B][8192] buffers of 16.8 MB. Remove `moe_out` (sum per wave into [T][E], same order); run the
  MTP block over a long prompt in chunks so `mtp_in` needs fewer rows; alias buffers whose lifetimes do not
  overlap, with a lifetime table in a comment and asserts. ~150-200 MB.
- **n-gram read buffer** (`ngram.c`, `max_io` = 512 x 16 pages = 33.5 MB): read in waves of 512 pages
  (2 MB).
- **Ring 48 -> 28 slots** (`TRANSIENT_SLOTS`): prompt streaming keeps at most 12 + 12 reads in flight.
  +46 MB. Update the unit tests' ring checks.
- **No cache slots for the MTP layer when MTP is off** (`qw_experts_params` gets the active layer count):
  ~2.4% of the cache, only with MTP off.
- **Draft copy only when it pays**: the 286 MB IQ4_NL copy gained 1% at 8G and probably loses at ~5 GB.
  Measure at 8G and 5.5G; build it only above the measured cache size (or let the tuner decide).

## Step 3: kernels with identical output

- **AVX2 `quantize_q8_K`** (today the scalar one runs): bit-identical to `kernels_scalar.c` (first element
  with the largest magnitude keeps its sign, `iscale = -127/max`, round to nearest even, clamp 127, SIMD
  block sums). `test_quant(QW_Q8_K)`.
- **One-pass DeltaNet update** (`dn_step` in model.c, new `qw_k.dn_step` with a scalar twin): per row,
  decay, dot with k in `dot_f32_avx2`'s exact 4-accumulator order, the update with `fmaf`, then the dot
  with q. The 64 KB state per head is swept once instead of ~4 times per token; a verify pass does this
  per token. `memcmp` test against the current code. Expected -10 to -15 ms per pass.
- **Small integer-exact kernel changes**, each with `memcmp` tests including the worst-case inputs:
  IQ4_XS `madd` with the scale (max pair sum 32258 fits int16), Q5_K high-bit extraction by shifts,
  Q6_K correction sum in SIMD.
- **F16C conversion** in common.h behind `#ifdef __F16C__` (plain x86-64 files keep the software path),
  tested on all 65536 halves and many floats; **`-O3`**. Keep each only with a results row.
- Not doing: early exit in `top1` (already vector exp, <1 ms per pass), the n-gram history ring
  (~15 us per token), RoPE tables (~0.1 ms per token). `dot_f16` with more accumulators changes the sum
  order: only with check-full, if the benchmark shows attention gains.

## Step 4: fewer barriers (bit-identical)

The hc mixers take ~19 ms per pass, mostly waiting at barriers on 2 P + 8 E cores.
- `qw_matmul_multi`: quantize the input once and run the matrices that share it in one pool dispatch:
  attention + indexer projections (5 -> 1), DeltaNet input projections (2 -> 1), shared-expert gate + up
  (2 -> 1), n-gram key + value (2 -> 1).
- Run the small hc tasks on the caller's thread for T = 1-3 (`run_tasks`), and parallelize the per-token
  attention norm/RoPE/gating loops for T >= 4.
- The pool's `gen`, `next`, `done`, `sleeping` on separate 64-byte lines (Linux and Windows).
- Core pinning (math threads on distinct physical cores, performance cores first; dynamic task stealing
  stays): an experiment, kept only with rows. Static task splits are not done (they lose on hybrid CPUs).
- Expected -8 to -15 ms per pass.

## Step 5: prompt speed

- **AVX-VNNI** (`kernels_avxvnni.c`) for Q4_K, Q5_K, Q6_K, IQ4_XS and IQ4_NL (`dot`, `dotn`): no product
  pair saturates, so the integer sums equal the AVX2 path's and the output stays bit-identical (`memcmp`
  tests, run when `qw_cpu_has_avxvnni()`; this laptop has it).
- **4-row `dot_rows`**: only if bench-kernels shows a decode gain (decode runs at RAM bandwidth).
- **Tiled integer matrix multiply for prompt batches only** (`T >= QW_STREAM_MIN_T`, never decode or
  verify): unpack a tile of 4 weight rows once and apply it to 8-32 tokens, in `mm_task` and in `moe_task`
  when an expert has 8+ tokens. Changes the sum order: relative error <= 1e-5 against `dot` in
  test_kernels, then **check-full**.
- Expected prompt ~1.6-2.2x (MoE is 22 of ~50 ms per prompt token, its expert math 13).

## Step 6: SSD and repack

- `qw_experts_wait_any`: when nothing is ready, compute whichever expert arrives first instead of
  waiting on the first in the list.
- Experts asked for only by draft tokens do not raise use counts unless the draft is accepted (rejected
  drafts add ~25% SSD reads per emitted token and push useful experts out). A cache-policy change: rows.
- Sort each layer's misses by file offset and wake the I/O threads once per request.
- `repack.py`: hash while writing (no second 35 GB read) and read experts in batches of 16-32 per tensor
  instead of 31,488 seeks (repack took 1836 s, 1278 s of it experts.bin, from the USB drive). Output files
  and manifest byte-identical (`test_repack.py`, plus one real repack timed).
- Not doing: io_uring (Linux only; the SSD is at its ceiling at any queue depth), O(1) job queues and slot
  search (~0.1 ms per token), async n-gram reads (<1% of a token).

## Step 7 (optional, decide after step 6): token-0 wavefront

During an MTP verify, token 0 is certain. When its layer-L experts are ready while draft-only experts
are still loading, run token 0 through layer L+1 and request its (exact) layer-L+1 experts early. Causal
order is kept, so the output should stay bit-identical (mtp_equal, check-full). The cost: layer L+1's
weights are read from RAM twice (~2-3 ms per layer), so it only pays when the SSD wait is longer.
Keep only with clear 8G pairs. Ceiling: the oracle's +20-25%.

## Owner decisions still open

1. MTP cutoff for untuned runs: 1.0 GB/s (recommended) or 1.5.
2. 10G rows instead of 16G on the laptop (recommended).
3. Step 7: decide after step 6 (recommended).
4. 3-bit experts: plan separately or not at all (changes the model and the correctness bar).
5. Chat Ctrl-C while reading: done as "keep the part read"; say if "clear the conversation" is preferred.
