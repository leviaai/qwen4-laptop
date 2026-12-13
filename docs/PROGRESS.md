# Progress and lessons

Newest first within each section. Dates are 2026.

## Plan step 3: rented Linux box (10 Dec)

The box (vast.ai container): AMD Ryzen Threadripper PRO 3955WX, 16 cores / 32 threads, AVX2 + FMA (no
AVX-512 used), 125 GB RAM, 211 GB overlay disk. Not the old EPYC 7282 box: its rows are not comparable
with the older ones.
- **fio read 5.2 GB/s, above the drive's rating, so the host may be caching reads.** Unthrottled SSD
  rows on this box may therefore be optimistic; the `--io-limit 2G`/`1G` rows are not affected as long
  as the real disk is faster than the limit.
- llama.cpp built at 279ba5e (tests/ref_small/llama_commit.txt).
- Model: the two UD-Q4_K_M splits from the pinned Hugging Face commit 3260a77d6f04, downloaded once.
- wikitext-2 test text from llama.cpp's scripts/get-wikitext-2.sh source (ggml-org/ci
  wikitext-2-raw-v1.zip); wiki.test.raw SHA-256 173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08.
- `base.kld` command (settings read from tests/ref_small/kld/base.log; the old box's PPL was 6.4170):

      llama-perplexity -m <split 1> -f wiki.test.raw -c 512 -b 2048 --chunks 40 -t 16 \
          --kl-divergence-base ~/ref/kld/base.kld

- **The new base is not the old base.** Same llama.cpp commit, model SHA-256 and settings, but PPL
  6.4731 here vs 6.4170 on the old box, different from chunk 1 on (3.7072 vs 3.6869). This box repeats
  its own numbers exactly (4 chunks rerun with another job running: identical), so the old box most
  likely used a different wikitext file (its source and hash were not recorded). The KLD rules
  are relative to a floor on the same base, so all floor logs are recomputed against the new base; the
  old ones (now tests/ref_small/kld/old_base/) belong to the old base and must not be compared
  with new numbers.
- Reference dumps for all 20 prompts remade (~/ref, 27 GB). tests/golden_small came out byte-identical
  to the old box's, so llama.cpp's numerics are the same here; this supports the text, not the CPU, as
  the cause of the PPL gap above.
- `make test` with the model: tokenizer ids identical on all 20 prompts; every block of all 40 layers
  matches llama.cpp on its own inputs (cosine >= 0.99999, same top-8 experts). PASS.
- `make check-full`: **PASS** (review-fixes at fce9751, 16 threads, floors on the new base):

  | check | engine | llama.cpp floor | rule | margin |
  |---|---|---|---|---|
  | teacher agreement (6601 tokens) | 96.62% | 97.12% (--no-repack) | >= floor - 1 pt | -0.50 pt |
  | mean KLD (40 chunks) | 0.026391 | 0.025658 (-ub 1) | <= 1.10 x | 1.03 x |
  | 99% KLD | 0.298238 | 0.281382 | <= 1.10 x | 1.06 x |
  | same top token | 93.57% | 93.36% | >= floor - 0.5 pt | +0.21 pt |
  | perplexity | 6.4899 | 6.4642 | within 0.5% | +0.40% |

  The 40-chunk floor (floor_ub1.log) and the 8-chunk quick floor are committed in tests/ref_small/kld.
- **Benchmarks** (bench/results.csv, 14:49-15:01, one series back to back, machine vastai-tr3955wx).
  llama.cpp at the start, middle and end: prompt 111.5 / 114.6 / 111.6, generation 15.84 / 15.98 / 15.87
  tok/s, so the box was steady. The rows say `a982028-dirty`, but the only change was results.csv itself,
  which bench.sh appends to between rows; bench.sh now leaves results.csv out of the dirty check.

  | setup | prompt | gen | hit | SSD MB/tok |
  |---|---|---|---|---|
  | in RAM, MTP / off | 78.9 / 84.0 | 21.98 / 16.80 | | |
  | 16G, MTP / off | 60.5 / 63.4 | 19.61 / 14.63 | 91.5% / 93.3% | 45 / 42 |
  | 8G, MTP / off | 61.3 / 64.1 | 15.85 / 12.27 | 74.0% / 82.5% | 138 / 110 |
  | 8G @ 2 GB/s, MTP / off / off + prefetch | 25.8 / 26.7 / 26.7 | 9.92 / 10.00 / 9.99 | | 138 / 110 / 117 |
  | 8G @ 1 GB/s, MTP / off / off + prefetch | 15.5 / 16.1 / 16.1 | 5.22 / 7.58 / 7.31 | | 138 / 110 / 117 |

  - **MTP hit rates, each expert counted once:** 8G 74.0% (was reported as 81.5%), 16G 91.5% (was
    94.0%). With MTP off nothing changes (82.5%, 93.3%), as expected: there were no repeats to overcount.
  - **Slow disks, sleeping throttle:** at 2 GB/s MTP is neutral (-1%). At 1 GB/s MTP is 31% slower (the
    spinning-throttle rows said 17%). The `--no-mtp` advice for ~1 GB/s disks stands, more strongly.
    The tuner should pick 0 drafts there.
  - Prefetch is still no gain: neutral at 2 GB/s, -4% at 1 GB/s, with 54% of prefetched experts used.
    It stays off.
  - vs llama.cpp in RAM: generation +6% (MTP off) and +38% (MTP on), prompt -25% (84.0 vs 112.5).
  - README table replaced with these rows.
- **Merged and released (10 Dec, owner approved):** main fast-forwarded to review-fixes; `v0.9.1-linux` built
  with `make release` from a clean `git archive` of the tag, and install.sh points at it. A git archive
  export has no history, so `git describe` gave "unknown": the Makefile now takes `QW_VERSION` from the
  environment (`QW_VERSION=v0.9.1-linux make release`).
- Not fixed: gcc warns that `snprintf` in main.c `dump_tap` (debug tensor dump names) may truncate to
  64 bytes. Debug path only.

## Status (9 Dec, night)

| Milestone | State | Evidence |
|---|---|---|
| M0 facts and reference | done | docs/FACTS.md; ~/ref has dumps for all 20 prompts (llama.cpp 279ba5e, UD-Q4_K_M) |
| M1 repacker and loader | done | `make check-loader`: every tensor matches the GGUF SHA-256 |
| M2 tokenizer and single layers | done | token ids identical on all 20 prompts; every block of all 40 layers matches llama.cpp on its own inputs |
| M3 full forward pass | done | check-full PASS with the single-token KLD floor (decided 9 Dec, below) |
| M4 experts from SSD | done | check-full at 16G and 8G identical to in-RAM |
| M5 n-gram from SSD | done | row cache, deduplicated sorted page reads; 0.5-0.9 ms/token |
| M6 smart cache and prefetch | done except prefetch | hit rate at 8G 70.6% -> 82.3%; prefetch neutral at 2 GB/s and 1 GB/s (within 1%), stays off |
| M7 MTP | done | MTP-on output identical to MTP-off (tests/mtp_equal.sh, greedy and sampled); 80% acceptance, 2.46 tokens/pass; generation +38% in RAM, +33% at 8G |
| Prefill | behind llama.cpp | 62 vs 83 tok/s in a same-window comparison; needs a tiled integer GEMM (M8) |
| v0.9 Linux release | released as v0.9-linux | static binary, install.sh (peak-space check, --keep-gguf), `qwen4 doctor` |
| M8 prompt GEMM | on hold | owner's decision 9 Dec: real laptop numbers first |

### Review fixes (10 Dec): checked with the model, merged into main, released as v0.9.1-linux
Built and tested in WSL (Ubuntu 24.04, gcc 13): `make test` (with the new tests/test_units.c), `make asan`,
`make tsan`, `tools/test_repack.py`. Each new test was checked by putting the old bug back: it fails.
- install.sh: the GGUF comes from the pinned Hugging Face commit (3260a77d6f04), not `main`, so a
  re-upload cannot break installs. The SSD check walks through LUKS/LVM/RAID; inside a VM a "rotational"
  disk only warns (WSL and many cloud disks report rotational on SSDs), and doctor measures it.
- Expert hit rate counts each expert once per request. An MTP verify asks for T x U ids and repeats
  counted as hits: **every MTP hit rate in README and results.csv is overstated** (on a test workload
  94.4% reported vs 92.7% real). SSD MB/token was always right.
- `--io-limit` sleeps instead of spinning 4 I/O threads: **the 2 GB/s and 1 GB/s rows were measured with
  the spinning throttle** and need measuring again, with the MTP-off and prefetch-off advice they support.
- Budget: the bypass ring is TRANSIENT_SLOTS x the real blob size, used by both the size check and the
  subtraction (was a guessed 60 x 2400 KB that could wrap `size_t`).
- Sampler top-k: heap instead of a selection sort. Default --top-k 20: 2.5 -> 0.28 ms per token; --top-k 0:
  124 -> 0.7 ms (WSL, 248,320 vocab). Same tokens as before (ties now go to the lower id).
- `--mtp-max` at most 6, tied to QW_STREAM_MIN_T: a verify pass of 8 took the prefill path. Also fixed:
  qw_dec_next can return K+2 tokens after a feed, so `--mtp-max 7` overflowed an 8-slot buffer in run/bench.
- Chat: buffer sized with --system and checked; lines of any length (qw_read_line); a cut answer is closed
  with <|im_end|> before the next turn. Ctrl-C stops an answer; at the prompt it exits and the warm-start
  file is saved; a second Ctrl-C ends the process. Worker and I/O threads block SIGINT.
- JSON: a trailing backslash or a short \u escape read past the end (ASan confirmed); nesting capped at 64.
- repack.py finds tensors by name in either split (same output for the real file: same 788 backbone
  tensors in the same order, checked on the real headers).

Checked with the model on 10 Dec (plan step 3, above): make test, check-full, bench rows, README re-measured.

### Windows port and self-tuner (10 Dec, overnight): on branch `windows-port`, not yet run with the model
Plan steps 1-2 (docs/PLAN.md). Built with MinGW-w64 GCC 13 from WSL (`make windows`); the tests run
natively on the test laptop (i5-1335U, 2P + 8E cores, Windows 11) and on GitHub's windows-latest.
- `src/platform_win.c`: unbuffered overlapped reads (one event per thread), mapped backbone, Win32 pool,
  waitable-timer sleeps, UTF-8 console in and out, Ctrl-C with the Linux behaviour, memory = min(free RAM,
  free commit), performance/efficiency cores, power throttling (EcoQoS) off. `main.c` has no OS calls left.
- `install.ps1`: same checks and pinned GGUF as install.sh; tested on the laptop up to the model download
  (space message; with a fake model: SSD check, release download, checksums, CPU check, doctor).
- Self-tuner (`src/tuner.c`, `qwen4 tune`, `--no-tune`): threads measured on a Q4_K matvec workload
  (190 MB, fewest threads within 3% of the best); on the first run with a model, MTP drafts 3..0 and
  prefetch measured with 48-token prompts + 32 greedy tokens; kept in tune.json per CPU, model folder and
  RAM budget (within 20%). bench.sh passes `--no-tune`: rows record the settings they name.
  Laptop: 8 of 10 cores (30.2 GB/s; all 10: 28.9; the 2 P-cores alone: 20.0). WSL (6 vCPU): 5-6.
- Automatic budget margin 2 GB on Windows (SPEC.md), 1 GB on Linux.
- **Not yet tested with the model**: the generation half of the tuner, unbuffered reads of the real
  experts.bin and ngram.bin, chat in a real console (UTF-8 holdback, a real Ctrl-C key press: the test
  sends a generated event), Defender's first-read scan. All are plan step 5.

### Tuner and windows-port with the model (10 Dec, step 3 box)
windows-port rebased onto main (v0.9.1-linux). `make test` with the model and `make check-full` pass,
with the same numbers as main (check-full run with QWEN4_NO_TUNE=1, so the check did not tune).
`qwen4 tune -m ~/packed` (Threadripper PRO 3955WX, 16 cores, uncapped disk), about a minute each:

| --ram-budget | threads | MTP drafts | prefetch | tuner's tok/s |
|---|---|---|---|---|
| 8G | 14 (67.2 GB/s; best 68.7 at 15) | 3 (3: 16.42, 2: 16.12, 1: 14.31, 0: 12.03) | on (17.96) | 17.96 |
| 16G | 15 (68.7 GB/s; 14 gave 67.1, just outside 3% of 69.3 at 16) | 3 (3: 22.93, 2: 20.50, 1: 20.46, 0: 16.81) | on (25.38) | 25.38 |

- **Prefetch "on" is not confirmed.** The tuner measures it last, after four runs that may have warmed the
  cache, and on its short workload (48-token prompt + 32 tokens). A bench A/B right afterwards (4 rows each,
  alternating, bench/results.csv "tuner prefetch A/B") gave 8G 15.27 / 8.73 tok/s without prefetch and
  9.21 / 9.35 with it; 16G 19.53 / 19.44 without and 15.80 / 20.01 with it. The box had turned noisy
  (8G MTP-on was 15.85 an hour earlier; two prompt rows fell to ~26 tok/s), possibly the host's read cache
  after a 21 GB archive was written. No sign of a prefetch gain. Before step 5 trusts the tuner's prefetch
  choice: measure on/off alternately and repeat, not once at the end.
- Threads: the pick moves between 14 and 15 with < 2% noise. Both are fine; the sweep tests only
  2, 4, 8, 14, 15, 16.
- tune.json holds one record: the 16G run replaced the 8G one, so switching budgets re-measures each time.
- MTP 3 drafts is right here at both budgets (the disk is fast); the 1 GB/s rows say 0 drafts on slow disks.


### Tuner fixes after the box (10 Dec, laptop): on branch `windows-port`, not yet run with the model
- Prefetch is measured in 3 off/on pairs whose order alternates (off-on, on-off, off-on), each run on its
  own slice of the benchmark document, so cache warm-up and drift favour neither side. It is turned on only
  when it wins all 3 pairs and its mean is > 3% above off's. Prints both means and the pair count. The
  recorded tok/s is the mean of the chosen setting. Costs 4 more short runs than before (a minute or two).
- tune.json is version 2: up to 8 MTP/prefetch results, one per model folder and RAM budget (within 20%);
  the closest budget is used, a new measurement replaces the one at a close budget, and the oldest goes
  when all 8 are used. A new thread count from `qwen4 tune` drops the results (they were measured with the
  old count). Version 1 files still load (their one result is kept), so nobody re-measures on upgrade.
- Unit tests cover the replacement, eviction, budget matching, version 1 files and the round trip; make test,
  asan, tsan (WSL) and the Windows tests pass. Still to do with the model (step 5): check that prefetch
  comes out off on the laptop's SSD and on the USB drive, and how long the measurement takes there.

### Step 5 on the laptop (10 Dec): install and the low-RAM start
Laptop: Intel Core i5-1335U (2 P + 8 E cores, AVX-VNNI), 16.8 GB RAM, internal NVMe; Windows 11 Home.
- **Pre-release v0.10.0-rc1** (owner approved): Windows exe, Linux binary, repack.py, gguflib.py,
  install.ps1, SHA256SUMS, built with `QW_VERSION=v0.10.0-rc1 make release release-windows` from a
  `git -c core.autocrlf=false archive` export (a plain `git archive` on Windows writes CRLF files).
  Marked pre-release; "Latest" stays v0.9.1-linux.
- **Real install** with `irm .../v0.10.0-rc1/install.ps1 | iex`, download to the USB drive (D:), model to
  C:: 54.5 min in all (download ~30 MB/s; repack 1836 s, of which experts.bin 1278 s). Stopping the
  download (curl killed at 10 GB) ends the installer with its "run it again" message; the second run
  resumed from byte 11003228160. doctor: SSD 1.31 GB/s random 2 MB reads (one thread).
- **Bug found: the automatic budget could refuse to start.** With 6.0 GB free (desktop and browser open),
  auto_budget gave 3.9 GB, and the engine then stopped: "the backbone and buffers alone need 3.9 GB".
  Fixed: an automatic budget below what the engine needs is raised to that plus a 512 MB expert cache,
  with a warning (the OS pages other programs out); an explicit `--ram-budget` still stops the engine
  when too small. The automatic budget is applied after loading, so it can no longer fail the load
  itself; tune.json keys on the budget before raising. doctor says the same instead of a plain plan
  line. Checked with 3.5 GB held by another process: starts, warns, answers, peak RSS 3.73 GB, 2.6 tok/s.
- First answers (cold cache, Defender not excluded, MTP 3): 3.05 tok/s at a 5.0 GB auto budget.
- **Correctness on Windows, real model:** golden_small layers 0-1 pass on both prompts; tokenizer ids
  match llama.cpp on all 20 prompts; every block of all 40 layers matches on its own inputs (cosine
  >= 0.99999, same top-8). The golden_small tensors had never been committed (`*.bin` was ignored), so
  that test had only ever run on the boxes that had them locally; they are in the repo now (9 MB).
- **check-full on Windows: PASS** (qwen4.exe, 8 threads, automatic budget, floors from the step 3
  reference pack; no llama.cpp on the laptop; 87.8 min). Next to the step 3 box (Linux):

| check | Windows laptop | Linux box | rule |
|---|---|---|---|
| teacher agreement | 96.64% (floor 97.12%, -0.48 pt) | -0.50 pt | >= floor - 1 pt |
| mean KLD | 0.026540 (1.03x floor) | 1.03x | <= 1.10x |
| 99% KLD | 0.296213 (1.05x) | 1.06x | <= 1.10x |
| same top token | 93.38% (+0.02 pt) | +0.21 pt | >= floor - 0.5 pt |
| perplexity | 6.4584 vs 6.4642 (-0.09%) | +0.40% | within 0.5% |

  The Windows build (MinGW, same kernels) lands where the Linux one does; the small differences are
  the thread count (8 vs 16 changes the order of float sums).

### Step 5 speed on the laptop (10 Dec, bench/results.csv, machine laptop-i5-1335U)
On the charger, desktop and browser open (5.8-9.8 GB free), Defender on, internal NVMe (doctor 1.2-1.3
GB/s), qwen4.exe built from 721788d (the 8abbd16-dirty row: an uncommitted main.c edit that was not in
the binary). Cold runs (--no-warm, --no-tune), bench prompt (494 tokens) + 256 greedy tokens.

| setup (8G unless said) | prompt tok/s | gen tok/s | hit | SSD MB/tok |
|---|---|---|---|---|
| automatic budget (~4.5 GB) | 13.4 | 2.26 | 21.9% | 429 |
| 8 threads, MTP 3 (defaults), 3 runs at different times | 8.3-9.9 | 1.80-2.91 | 74.7% | 140 |
| threads 2 / 4 / 6 / 10 | 9.1 / 9.6 / 10.1 / 13.2 | 2.61 / 2.67 / 2.06 / 3.66 | 74.7% | 140 |
| 2 threads on the 2 P cores only (affinity) | 5.8 | 1.85 | 74.7% | 140 |
| MTP off / 1 / 2 drafts | 13.2 / 12.7 / 9.0 | 2.55 / 1.53 / 1.89 | 82.6-75.5% | 110-137 |
| prefetch on, off (3 alternating pairs) | | on 2.10, 2.35, 3.46; off 1.80, 2.62, 3.57 | | 143 vs 140 |
| warm start (last run's hot experts preloaded) | 10.9 | 3.12 | 80.1% | 110 |
| sustained, 1200 tokens (`run`, essay prompt) | | 2.93 over 420 s | 79.3% | 126 |
| 16G on this 15.6 GB machine | 13.5 | **0.43** | 91.8% | 45 |

- **Noise is large.** The same setting gave 1.80 to 3.57 tok/s within an hour, and speeds rose over the
  series (background work, perhaps Defender scanning the model, early on). Only alternating pairs say
  anything; single rows here do not rank settings that are within ~40% of each other.
- **This laptop is compute or memory-bound at 8G, not SSD-bound.** At 8G it reads 140 MB/token at ~2.6
  tok/s = 0.36 GB/s, a third of what the SSD gives; the ~4.5 GB automatic budget reads 429 MB/token at
  2.26 tok/s = 0.97 GB/s (SSD-bound) and is barely slower. Thread count barely matters (2 to 10 threads:
  2.1-3.7, inside the noise), and prompt processing is 9-13 tok/s (TTFT ~40-60 s for a 494-token
  prompt). The kernels (M8: AVX-VNNI, which this CPU has; P/E-core placement) are the lever here, not
  the cache.
- **MTP gains little here** (off 2.55, K=3 1.80-2.91): on a slow CPU the verify pass costs nearly what it
  saves. The tuner picked K=3 at 8G and K=0 at the automatic budget.
- **Prefetch: no gain** (on wins 1 of 3 pairs); the tuner also left it off at both budgets.
- **Sustained:** 2.93 tok/s over 7 minutes on the charger: no sign of thermal throttling.
- **A budget above the free RAM is a trap:** 16G with 6.5 GB free paged the engine's own expert cache
  out (peak RSS 10.45 GB of 16) and ran at 0.43 tok/s. The engine now warns when --ram-budget is more
  than 1 GB over the free RAM.
- **The tuner takes 8-9 minutes here** (496 s at 8G, 547 s automatic): 15 runs of 48 prompt + 32
  generated tokens at ~2-3 tok/s. README and the message said "a minute or two"; now "a few minutes".
  Its per-setting numbers are as noisy as the rows above (MTP 3: 3.77, MTP 0-2: 1.6-1.8 in one pass).
- Not measured yet: battery, a Defender exclusion, the model on the USB drive, an 8 GB machine
  (msconfig). llama.cpp on this laptop: see the next section.

### Step 5: llama.cpp on the laptop and the first speed work (10 Dec, laptop-i5-1335U)

**llama.cpp on the same laptop** (commit 279ba5e94, built for Windows with MinGW in WSL: llama-bench and
llama-perplexity, -mavx2 -mavxvnni; GGUF on the internal SSD, packed model's ngram.bin moved to the USB
drive for room; `llama-bench -p 512 -n 256`, mmap, no RAM limit, ~9 GB free):

| threads | prompt tok/s | gen tok/s |
|---|---|---|
| 8 | 6.57 | 3.20 |
| 10 | 4.80 | 3.47 |

llama.cpp memory-maps the whole 36 GB GGUF and lets the page cache decide what stays: with ~9 GB free it
reads experts through 4 KB page faults. That is the 16 GB laptop baseline the v1 goal names.

**Where the engine's time went** (`qwen4 run -v`, 8G, MTP 3, per emitted token): SSD wait ~80-90 ms,
backbone ~70 ms (Q8_0, 2.4 GB, memory-bound at ~25 GB/s, shared by the 2.3 tokens of each MTP pass),
expert math ~28 ms, and **14 ms in the hyper-connection gate**: MinGW's libm `expf` costs ~50 ns, and the
gate called it per element. Fixes:
- **Vector sigmoid** (`qw_k.sigmoid`, scalar twin and a bit-exact test): hc gate 14 ms -> 0.4 ms; also used
  for the DeltaNet and attention output gates. Profile 4.07 -> 4.74 tok/s.
- **One slot size per blob size** in the expert cache: the MTP head's experts are bigger than the others,
  and every slot was sized for the biggest. Slots are now grouped by blob size (same slots per layer), which
  fits more experts in the same budget. Profile 4.74 -> 4.89 tok/s.

**Rows after both changes** (d5a9e60, back to back, 9.1-9.8 GB free, on the charger):

| setup | prompt tok/s | gen tok/s | hit | SSD MB/tok |
|---|---|---|---|---|
| 8G, MTP 3 (two runs) | 15.84 / 15.35 | **5.58 / 5.57** | 78.1% | 116 |
| 8G, MTP off | 15.51 | 5.22 | 85.2% | 93 |
| automatic budget (7.7 GB picked), MTP 3 | 15.14 | 5.05 | 72.2% | 147 |
| llama.cpp, 8 / 10 threads, no limit | 6.57 / 4.80 | 3.20 / 3.47 | | |

The engine at an 8 GB budget generates 1.6-1.7x llama.cpp's speed with no limit, and processes prompts
2.4x faster. The earlier 1.8-3.6 tok/s rows above were the noisy series before these fixes.

**What does not help here:**
- **The SSD is the ceiling for misses:** random 1.75 MB direct reads top out at 1.38 GB/s (Micron 2400,
  QLC), and one I/O thread already gets 1.19 GB/s. More I/O threads or a deeper queue gain nothing.
- **Prefetch** of the next layer's likely experts, N = 3 to 10: 1-2%, inside the noise. Off stays the
  default; the tuner no longer measures it.
- **Pool dispatch:** 1.6 us per task (about 200 us when the workers had gone to sleep): not a cost.

**Tuner:** now one warm-up and MTP 3 against off in alternating order (on, off, off, on), prefetch no longer
measured: 60 s at 8G on this laptop (was 8-9 minutes). It picked MTP 3, which matches the rows.

**Still slow:** time to first token is ~32 s for the 494-token bench prompt (15.8 tok/s). Prompt
processing and the SSD wait are the two remaining big costs (step 6).

**More speed work (11 Dec, back-to-back A/B pairs against the previous exe, 8G, MTP 3):**

| change | before | after |
|---|---|---|
| prompt batches of 512 tokens (was 256): a 494-token prompt read most experts twice | TTFT 31.0 / 33.3 s, prompt SSD 54 MB/tok | TTFT 28.3 / 28.9 s, 31 MB/tok; generation unchanged |
| draft confidence (`top1`) with the vector exp: a libm `exp` per vocabulary entry (248k) per draft | 5.38 / 5.50 tok/s | 5.69 / 5.79 |
| expert cache: a miss always takes the coldest slot (no admission rule), ageing every 64 tokens | 5.78 / 5.79 tok/s, 119 MB/tok; 1000 tokens: 4.86 tok/s, 108 GB read | 5.88 / 5.88, 113 MB/tok; 1000 tokens: **5.26**, 102 GB |

- **Prompt time is now mostly compute:** with half the SSD reads, TTFT fell only 12%. Profile of the 494-token
  prompt: MoE 22 ms/token (expert math 13), DeltaNet 17 (in-proj 9.3), hc mixer 5.7, attention 4.2. The
  matmuls already reuse each weight row for 4 tokens; a better integer kernel (AVX-VNNI on this CPU) is the
  lever there.
- **The MTP draft head was not in the profile:** each draft computes all 248k logits from the 508 MB Q8_0
  output matrix at ~20 GB/s, about 25 ms. `-v` now times it and prints draft and verify time per pass
  (1000 tokens: draft 58 ms, verify 296 ms per pass). Drafting over a vocabulary prefix would save at most
  ~5% and costs acceptance in Chinese, Japanese, Russian and Arabic (ids above 131072 are 3-64% of their
  generated tokens), so it was not done.
- **2 against 3 drafts, confidence 0.8 against 0.65:** inside the noise (5.31-5.79 tok/s); defaults kept.
  The first run of every series is the slowest; only later runs compare.
- **Cache policy, measured offline:** a recorded request trace (1000 greedy tokens, essay prompt, 57 slots
  per layer) replayed against policies: current 80.6% hits, without the admission rule 82.3%, plus ageing
  every 64 tokens 82.6%, decaying counts (any half-life 16-128 passes) 82.3-82.4%, LRU 78.7%, Belady's
  optimum 88.4%. Filling free slots during the prompt adds 0.2-0.5 pt. The spec's rule "a cold expert can
  never evict a frequently used one" froze the cache and was dropped for requests (prefetches keep it).

**Overnight speed work (11 Dec, laptop, 8G, MTP 3, bench prompt; runs rotated A/B/C... to beat heat drift):**

- **Screen-off Modern Standby caps this laptop's CPU at ~1 GHz** even when the system is kept awake
  (`ES_SYSTEM_REQUIRED`): every run between 02:46 and 03:48 was 2x slow (perf counter 77% of the 1.3 GHz
  base, against ~250% with the display on). The System log shows "entering Modern Standby" when the screen
  timed out. Unattended benchmarks need `ES_DISPLAY_REQUIRED` too (brightness can be 0). The engine already
  opts out of EcoQoS; this cap is the platform's, not the process's. Users chatting have the screen on.
- **Where a pass goes** (600 greedy tokens, 318 passes, 336 ms each): SSD wait ~106 ms, output matrix
  (verify once + each draft) ~60, DeltaNet 64 (in-proj 35), experts in RAM 55, attention 20, hc mixers 19.
  Weight traffic runs at ~23 GB/s, close to this laptop's RAM bandwidth, so faster arithmetic gains little.
- **The SSD is already at its ceiling with the engine's reads:** unbuffered random reads of experts.bin,
  4 s each: 1792 KB blocks 1.30-1.37 GB/s at 2 to 32 in flight; 1 MB 1.24-1.26; 512 KB 1.07-1.08;
  256 KB 0.84-0.89. Splitting blobs into smaller reads or adding I/O threads cannot help.
- **So the remaining lever is overlap** (SSD ~75 ms/token and RAM ~92 ms/token are paid one after the other
  today, ~6 tok/s; perfectly overlapped ~10). Prefetch guesses were measured for accuracy (of 12,233
  misses, how many the first 3/6/10/20 uncached candidates named):

  | guess point | 3 | 6 | 10 | 20 |
  |---|---|---|---|---|
  | A: next layer's router on this layer's FFN input (today's `--prefetch`) | 29% | 40% | 45% | 47% |
  | B: end of this layer, through the next layer's FFN mixer (misses only its attention) | 45% | 60% | 68% | 71% |
  | C: like B, two layers ahead | 31% | 44% | 51% | 54% |

  Speed (rotated pairs): base 6.13-6.20 tok/s; A with the admission rule +0 (noise); B, 3 guesses without
  admission: hit 80.5 -> 88.3%, wait 55 -> 39 ms/token, but 6.19-6.24 tok/s (the extra mixer + router per
  layer and the extra reads eat the gain); every C combination slower (5.2-5.8: 24-29% of its reads used).
  None kept. A token-wavefront schedule (token 0 runs layer L+1 while tokens 1-3 wait for their experts)
  is the structural way to overlap; not attempted.
- **Matmul task split 2/8/16 per thread against 4:** inside the noise. Kept 4.
- **Token embeddings through a file mapping:** +350 MB for the expert cache; hit 78.7 -> 80.5%, SSD
  112.9 -> 103.7 MB/token (deterministic on the greedy bench). Kept.
- **IQ4_NL copy of the output matrix for MTP drafts** (286 MB; the verify pass keeps the Q8_0 original, so
  output is unchanged): draft 56 -> 41 ms per pass, the same drafts accepted (83.3%), but the cache gives
  up 286 MB (hit 80.5 -> 79.0%, SSD +8%): 6.17 -> 6.24 tok/s in 3 of 3 pairs at 8G. Larger budgets gain
  more (the RAM costs relatively less). Kept, on whenever MTP is.
- **Drafts with the cheaper head:** max 4 / 5 at confidence 0.65 slower (6.0-6.1), confidence 0.5 slower
  (5.8); max 4 at confidence 0.8 6.34-6.35 against 6.23-6.28 (fewer wasted drafts, SSD 108.9 MB/token).
  One prompt only, so defaults kept; a candidate for the tuner.
- **check-full on 39fa046 (laptop, Windows): PASS**, every figure identical to b0bb24e's run (teacher 96.77%,
  mean KLD 0.026268, p99 0.287390, same-top 93.36%, perplexity 6.4884): neither change touches the main
  model's arithmetic. 53 min with the display awake, against 93 min for the run that crossed screen-off
  standby.
- **Final rows (bench/results.csv, 06:44-06:57; the commit column says 13ed97f, the docs commit on top of
  39fa046; "before" rows ran the e28f1a6 exe):** 8G pairs before/after 6.03/6.15 and 5.93/6.11 tok/s
  (hit 78.7 -> 79.0%, SSD 112.9 -> 112.2 MB/token: the embedding RAM and the draft copy nearly cancel at 8G);
  automatic budget (8.2 GB of 10.3 GB free) 6.01; 10G 6.70 (hit 87.2%, 68 MB/token). 1000 greedy tokens of
  the essay prompt at 8G: e28f1a6 5.27 tok/s, 39fa046 **5.79** (+10%: long generations draft more, so the
  cheaper draft head pays more).
- **Max 4 drafts at confidence 0.8, on more prompts** (1000 greedy essay tokens; 400 tokens of prompt 09,
  Chinese; two rounds each): essay 5.79/5.77 against default 5.86/5.75 tok/s, Chinese 5.86/5.22 against
  5.93/5.33. Fewer tokens per pass (1.76 against 1.88-1.91) cancel the cheaper passes. Defaults stay (3, 0.65).

**Oracle prefetch: how much earlier SSD reads could give (11 Dec, laptop, 8G, 400 greedy tokens of the essay
prompt, MTP 3).** One run recorded every MoE call's expert ids; replays of the same run (identical output)
prefetched the true experts of the next MoE call. Throwaway code (not committed); runs alternated with a
baseline, which drifted 3.2-5.8 tok/s with what else ran, so only side-by-side pairs count:
- **Perfect guesses, issued when layer L is routed, for layer L+1: +20-25%** (7.00-7.11 tok/s against
  5.68-5.84; expert hit 84 -> 99.8%, SSD 95 MB/token, the same bytes read earlier). Two layers ahead: +8%
  (6.27-6.29; 133 MB/token, the early loads push out experts still needed).
- The cache must let them in: with today's rule (a prefetch only replaces a less-used expert) the same perfect
  guesses gained nothing measurable (hit 87%).
- **Perfect guesses issued late** (end of layer L, the earliest point where last night's best guess B can be
  made): **+8%** (6.31 against 5.84).
- **Imperfect guesses lose:** 60% of the true experts plus 3 wrong per call 5.12 tok/s (SSD 236 MB/token);
  40% plus 5 wrong 4.18 (327 MB/token); 60% plus 4 wrong, issued late, 4.64 (279 MB/token). Each wrong
  guess is a full 1.75 MB read on an SSD that is already the bottleneck.
- **Conclusion:** the ceiling is +20%, and it needs guesses that are early (a whole layer ahead), nearly
  always right, and let into the cache. Last night's best guess named 45% of the misses in its first 3, so
  about 2 of every 3 guesses were wrong, and it is only available late. Not worth building now; revisit only
  with a much more precise predictor (e.g. one trained on recorded traces).
- **Defender:** real-time protection was on, with no exclusion, for every laptop run (overnight and these).

**Real use of v0.10.0-rc2 on the laptop, and a warm-start bug (11 Dec, afternoon).**
- **Free RAM is what users actually get:** with a browser, VS Code and WSL open, doctor saw 6.7-7.1 GB free,
  the automatic budget was 5.1-5.5 GB (under 2 GB of expert cache), and answers ran at 2.5-3.2 tok/s (hits
  23-37%, 340-430 MB/token). After closing the browser and `wsl --shutdown`: 10.1 GB free, 8.5 GB budget,
  the tuner measured 6.33 tok/s. On a 16 GB laptop with a normal desktop, ~7 GB free is typical; an 8 GB
  laptop will have far less. This, not the kernels, is the main limit on real-world speed.
- **Bug: the warm start kept the last topic's experts.** It restored each expert's saved use count, so after
  a chat the previous topic's experts outranked everything the new text used, and new experts evicted each
  other (a unit test with the old code: 1 of 8 newly used experts stayed cached). Bench at 8G after a
  five-message chat: 4.72/4.59 tok/s, 64.1% hits, 190 MB/token; with warmed experts at count 0: 6.01/6.27,
  79.9%, 107 MB/token; no warm start: 6.04/6.15, 79.0%. Same topic (bench after bench): old 5.86/5.74
  (76.4%), fixed 6.32/6.33 (80.3%). A five-message chat after the bench (greedy, identical hit rates in both
  rounds): old 4.3-5.0 tok/s per answer (mean 4.5), fixed 4.2-5.6 (mean 5.0; first two answers +25%).
  Fixed in 0323420. Rows (bench/results.csv, WARM=1, "warm start after a chat", 14:07-14:11): v0.10.0-rc2
  exe 4.74/4.66 tok/s, 0323420 6.26/6.24. The commit column of the "before" rows says 0323420 but they ran
  the rc2 exe (see notes); "-dirty" there is uncommitted docs only.
- **Chat runs slower than the bench** at the same budget: answers are short (20-200 tokens), MTP accepts
  less (2.0-2.4 tokens per pass against 2.33-2.4), and each new topic needs different experts. Expect
  4.3-5.5 tok/s in a chat at 8G on this laptop, against 6.0-6.3 on the bench.

**Pre-releases and where things stand (11 Dec, end of day).**
- **v0.10.0-rc2** (owner approved; tag on e24291b): the laptop speed work and the 1.5 GB Windows margin.
  **v0.10.0-rc3** (owner approved; tag on 241fbeb): adds the warm-start fix. Both built from a
  `git -c core.autocrlf=false archive` export with `QW_VERSION=... make release release-windows` in WSL;
  kernel and unit tests pass on the export; the Windows exe answered correctly with the real model; the
  files downloaded back from GitHub match SHA256SUMS. Both are marked pre-release ("Latest" stays
  v0.9.1-linux); on `windows-port` both installers default to rc3. `main` is unchanged (ba65f88).
- The owner's own install on the laptop (rc2) confirmed the free-RAM finding above; README now has a "Getting
  the best speed" section with the measured situations and recommendations.
- **Next:** test rc3 on another PC, ideally an 8 GB one (or msconfig "Maximum memory" 8192 MB on the laptop);
  then the battery run and a 5-minute sustained run; then decide on merging `windows-port` into `main`.
  Leads not pursued: a more accurate expert predictor (the prefetch ceiling is +20-25%, see above); a bolder
  automatic budget that lets Windows compress idle programs (to measure: `--ram-budget` above free RAM with
  a browser open, and whether the other programs stay responsive); the `<|im_end|>` that `run` prints after
  its answer (chat hides it).

**Quick fixes and the speed plan (11 Dec, late; branch `perf-rc4` from `windows-port`).**
- Two outside prompts listing speedups and bugs were checked against the code. About a third was already
  done (vector exp for the draft confidence, embeddings through a file mapping, slots per blob size,
  vector sigmoid, `qw_mkdirs`), several items save under 1 ms per pass, and two of the owner's ideas
  needed correcting (doctor and the MTP disk cutoff, below). The result is docs/PERF_PLAN.md: steps,
  gates, time (~18-22 working days) and expected speed (8G bench 6.0-6.3 -> ~6.8-7.6 tok/s; prompt
  ~1.6-2.2x). **10 tok/s at 8G is not reachable on this laptop** without fewer bytes per token or more
  RAM: the oracle overlap test topped out at 7.0-7.1.
- Fixed (d4449b5): expert cache leaks on close and a stats race with the I/O threads (TSan), MoE work
  area moved into the context, loader cleanup on failure, the draft copy freed, the output matrix skipped
  for prompt batches whose logits are dropped, Ctrl-C between prompt batches (chat keeps the part read),
  `run` no longer prints `<|im_end|>`.
- **tests/mtp_equal.sh had stopped testing anything:** its "off" run passed no flag, and MTP has been on
  by default since the tuner, so it compared MTP on with MTP on. Now `--no-mtp` vs `--mtp-max 3`, and
  `QWEN4=./qwen4.exe` works: 7/7 identical on the laptop.
- doctor vs the engine: chat does not refuse with an automatic budget (it raises it and warns since the
  10 Dec fix); doctor's plan line is still a fixed guess (backbone + 1.5 GB). Sharing the engine's exact
  sum needs the buffer total without allocating: PERF_PLAN step 1.
- MTP and disk speed: this laptop reads 1.2-1.3 GB/s (doctor) and MTP is faster here (5.22 tok/s off,
  5.5-5.76 on, 8G), so the proposed "off below 1.5 GB/s" would slow it down; the -17/-31% rows were a
  16-core server throttled to 1 GB/s. Recommended cutoff 1.0 GB/s, only when the tuner has not measured.

**Night of 13 Dec (laptop, unattended, 01:45-; branch `perf-rc4`; PERF_PLAN steps 2-4 items).**
Free RAM was ~8.4-9.8 GB with WSL shut down (VS Code open), so rows are at 5.5G, 6G and 8G; 10G pages here.

**Result (rows "final", base 6a0977b vs 5d82fc1, 3 alternated rounds, quiet machine; every pair won):**

| Budget | base tok/s | 5d82fc1 tok/s | SSD MB/token | expert hit |
|---|---|---|---|---|
| 5.5G | 4.19 | 4.25 (+1.4%) | 247.4 -> 239.0 | 53.5 -> 55.1% |
| 6G | 4.65 | 4.76 (+2.3%) | 207.1 -> 197.5 | 61.1 -> 62.9% |
| 8G | 6.07 | 6.64 (+9.4%) | 112.2 -> 100.2 | 79.0 -> 81.3% |

All of it comes from the expert cache policy; the two compute changes measured neutral.

**Checks on 5d82fc1: make test (Linux), tests/golden_small.sh (40 layers), tests/mtp_equal.sh 7/7 and
check-full PASS** (laptop, 8 threads, QWEN4_NO_TUNE=1): every figure identical to 39fa046's run (teacher
96.77% vs floor 97.12%, mean KLD 0.026268, p99 0.287390, same-top 93.36%, perplexity 6.4884), as expected:
the cache policy does not touch arithmetic and the compute changes are bit-identical. 51 min.

- **Cache policy from recorded traces (a6fd236, 5d82fc1).** The routing does not depend on the cache, so
  one recorded request trace per prompt (a temporary `QWEN4_TRACE` hook) replays exactly against any
  policy and any cache size. A Python simulator reproduced the engine's hits and misses exactly (bench at
  6G and 8G), and its predictions for the new policy matched the real runs to 0.1 MB/token. Seven traces:
  bench, code, Chinese, Japanese, a 2797-token document, a 900-token story, thinking; at 18/31/57/83 slots
  per layer (~5 GB / 6G / 8G / 10G):
  - counts halving every 64 passes was too slow: 6-16 passes read 2-4% less; decaying a little every pass
    (x0.933, half-life 10 passes) another 0-2%;
  - a prompt's misses went only to the bypass ring, so generation began with an empty cache; they now
    take empty cache slots (never an eviction): 1-10% less on a cold start, nothing once the cache is full;
  - together 3.4/5.6/9.5/15.3% less read on average at the four sizes, worse on no trace;
  - tried and not kept: an admission rule (miss enters only if hotter than the coldest; worse), LRU (much
    worse), counting each expert once per request (worse), more slots for the MTP layer (<0.4%), a recency guard
    (never evict an expert used in the last N passes: mixed, -0.4 to -1.0% on average but up to +3.3% on
    one trace), counting
    drafts' experts only once accepted (63a2b64, reverted in 9aec9da: more SSD reads, 207.1 -> 208.0 and
    112.2 -> 114.1 MB/token; rejected drafts' experts are often used by the next verify).
  - eviction is tuned out: around the kept policy (8 traces, 18-83 slots) half-lives 6/15/25 passes, a
    recency bonus or penalty in the score and LRU-2 are all within -0.3% on average or worse (LRU-2 +76%);
    the gap to the optimum below needs a prediction of upcoming experts, not a better eviction rule.
  - **Belady's optimum on the bench trace is 136 MB/token at 6G (now 197.5) and 68 at 8G (now 100.2):**
    a smarter policy still has room. The simulator (scratch, not in the repo) is ~150 lines; worth adding to
    tools/ with the trace hook if cache work continues.
- **One-sweep DeltaNet step (098652c) and qw_matmul_multi + pool counters on separate cache lines
  (61967b5): bit-identical, no measurable gain.** memcmp unit tests, ASan/TSan clean, prompt dumps and 96
  MTP tokens identical to the previous exe. Profile: dn recurrence ~0.4 ms per token less, hc mixer and
  in-proj unchanged; isolation rounds (rows "isolate") within +-2.5%. **The hc mixer is not barrier-bound
  as PERF_PLAN step 4 assumed:** hc down (260 x 8192) and hc up (8192 x 256) are 2.2 MB of Q8_0 each, 82
  calls of each per pass = ~360 MB per pass, ~16 ms at the laptop's ~23 GB/s, which is what it takes. The
  plan's -10 to -15 ms for the DeltaNet step was also far too high (the 64 KB state sat in L2). Owner's
  decision (13 Dec): the DeltaNet step kept (short, as clear as before); qw_matmul_multi and the pool
  cache lines reverted (~130 lines for no gain); worth retrying only if a profile shows dispatch time.
  The revert gives byte-identical prompt dumps and MTP tokens to 5d82fc1, so its check-full stands.
- Main thread pinned to the P cores (QWEN4_PIN experiment, not kept): no gain.
- **Prompt speed is bimodal on this laptop, ~18 or ~21 tok/s, whatever the exe** (rows tonight): every
  section of the prompt profile scales together, so it is the CPU's clock (turbo budget), not the code.
  Compare prompt speeds only over several rounds.
- **Draft copy of the output matrix at 6G: no difference** (with 4.22/4.19, without 4.14/4.23 tok/s).
  Without it the cache gains 286 MB (hit 61.1 -> 63.7%, SSD 207 -> 192 MB/token) but each draft reads the
  Q8_0 matrix; the two cancel. No budget rule added.
- **Ring 48 -> 28 (PERF_PLAN step 2) is not safe as planned:** a verify pass of T tokens pins up to 8T
  distinct experts per layer, and with a small cache they all land in the ring (pick_slot's fallback):
  32 at MTP 3, 56 at `--mtp-max 6`; past the ring a miss takes the coldest unpinned cache slot, so 28
  slots would only be safe while the cache has enough of them. Gain ~44 MB: skipped. (48 does not crash:
  checked at the smallest budget the engine accepts, 4.0G = 164 cache slots, with `--mtp-max 6`.)
- `--dump` on a long prompt (15_document, 2797 tokens) crashed: every intermediate of every layer is
  kept, realloc returned NULL. Now it stops with a message (807dee5).
- **Benchmarks between ~02:30 and 03:30 were unusable** (8G 2.4-5.9 tok/s for the same exe): Defender up
  to 81% CPU, a svchost at 72%, and Windows paging (pagefile grew to 11.3 GB, peak use 9.4 GB, C: free
  25.7 -> 20.6 GB; the crashed dump runs and 8G with ~8.3 GB free pushed it). After 03:45 the machine was
  quiet (2-9% CPU before each run, now noted in every row). Windows Update had downloaded KB5143579 with a
  restart pending and active hours 9-3. **For unattended runs: pause updates, shut WSL down after every
  build, and benchmark at a budget at least 1.5 GB below the free RAM.**
- A frequency-ranked draft vocabulary (drafts search only frequent tokens; the verify is exact, so the
  output is unchanged) could save most of the ~36 ms per pass the drafts spend on the output matrix. A
  prefix of the token ids is not a frequency rank for this vocabulary: ids below 64k cover 84% of the
  reference continuations overall but only 10-60% for Chinese, Japanese, Arabic, Russian and German. It
  needs a real multilingual token count (owner decision: the data source).

### Notes for later milestones
- M9 tuner: time `--mtp-max 0,1,2,3` on the machine's disk; on slow SSDs (<= ~1 GB/s) pick 0 or 1
  automatically instead of relying on users passing `--no-mtp` (8G@1GB/s: K=3 is 17% slower than off;
  31% on the step 3 box with the sleeping throttle).

### Speed (bench/results.csv, AMD EPYC 7282, 16 threads, ~500-token prompt + 256 greedy tokens)

This box is shared: speeds swing by up to 30% within minutes (llama.cpp prompt measured 58 at one
time and 83 at another). Only compare rows taken back to back. Pairs 3-5, 21:21-21:30, in RAM:

| setup | prompt tok/s | gen tok/s |
|---|---|---|
| llama.cpp (llama-bench -p 512 -n 256) | 82.95-83.25 | 11.52-11.60 |
| engine, MTP off | 61.7-62.8 | 12.80-12.83 |
| engine, MTP K=3 | 60.9-61.5 | **17.44-17.68** (80% accepted) |

Budgets and simulated slow disks (20:55-21:15, one run each, same window as each other):

| setup | prompt tok/s | gen tok/s | hit | SSD MB/tok | peak RSS |
|---|---|---|---|---|---|
| in RAM, MTP off | 63.1 | 12.80 | | | 19.9 GB |
| in RAM, MTP K=3 | 60.2 | 17.00 | | | 20.6 GB |
| 16G, MTP K=3 | 41.1 | 15.45 | 94.0% | 45 | 16.9 GB |
| 8G, MTP off | 50.9 | 10.70 | 82.3% | 112 | 8.34 GB |
| 8G, MTP K=3 | 49.6 | 14.19 | 81.5% | 139 | 8.34 GB |
| 8G @ 2 GB/s, MTP off | 23.8 | 8.88 | | 112 | |
| 8G @ 2 GB/s, MTP K=3 | 23.1 | 8.92 | | 139 | |
| 8G @ 2 GB/s, MTP off + prefetch | 23.8 | 9.00 | 83.5% | 118 | |
| 8G @ 1 GB/s, MTP off | 14.9 | 6.91 | | 112 | |
| 8G @ 1 GB/s, MTP K=3 | 14.3 | 5.73 | | 139 | |
| 8G @ 1 GB/s, MTP off + prefetch | 14.9 | 6.77 | 83.5% | 118 | |

- MTP pays when compute- or bandwidth-bound and costs when SSD-bound: drafts that are rejected still
  pull in their experts (+25% SSD MB per emitted token). At 1 GB/s MTP is 17% slower. The tuner
  (M9) must decide MTP per machine; until then `--no-mtp` is the advice for SATA-class disks.
- The 16G prompt figure (41) is lower than 8G (51) in this table only because of host load at that
  minute; profiles taken together show 16G at least as fast as 8G.

### KLD: root cause and decision (9 Dec)

The base logits come from llama.cpp's batched (ubatch 512) kernels; the floor rule compared the
engine with llama.cpp --no-repack at the same batch size. Generation is single-token, and
llama.cpp's own single-token path (ubatch 1) is as far from the base as the engine is. 8 chunks:

| run | mean KLD | 99% KLD | same top |
|---|---|---|---|
| llama.cpp --no-repack, ubatch 512 (current floor) | 0.017897 | 0.200194 | 94.51% |
| llama.cpp default, ubatch 1 | 0.026805 | 0.298947 | 93.97% |
| engine | 0.028881 | 0.289054 | 93.73% |

Against the single-token floor the engine is 1.08x mean, 0.97x p99, -0.24 pt same-top: inside the
rule. Decision (owner, 9 Dec): the KLD floor is llama.cpp's single-token run (`-b 512 -ub 1`), like
with like; docs/SPEC.md and tools/check_full.sh updated.
Attention sub-steps (QK-norm, RoPE, dense selection at 512 context, softmax, V) were not the cause.

## Lessons

### MinGW-w64 differs from glibc in ways the compiler does not report (10 Dec)
- `fmaf` from MinGW's runtime is not fused without `-mfma`: 20% of 20M results differed from glibc.
  kernels_scalar.c uses its own exact `qw_fmaf` (round-to-odd in double) on Windows.
- GCC spills AVX registers with aligned moves to a stack Win64 only aligns to 16 (GCC bug 54412): build
  with `-Wa,-muse-unaligned-vector-move`.
- A file opened without FILE_FLAG_OVERLAPPED serializes all reads on its handle, even from many threads.
- GenerateConsoleCtrlEvent does not wake a pending ReadConsoleW: the handler injects an Enter key.

### A new test must fail on the old code (10 Dec)
Each unit test added for the review fixes was run once with the old bug put back (spinning throttle,
repeats counted as hits, unterminated chat buffer, old JSON parser under ASan, old repack.py): all of
them failed, so they test what they claim. Statistics need the same care as math: the hit rate was wrong
for a whole milestone because nothing checked hits + misses against the experts actually asked for.

### A disk's "rotational" flag is unreliable in virtual machines (10 Dec)
WSL's virtual disk and many cloud block devices report rotational = 1 on SSD storage. The installer now
refuses a "hard disk" only on bare metal; in a VM it warns and lets `qwen4 doctor` measure the speed.

### Benchmark only back to back on a shared box (9 Dec)
llama.cpp's prompt speed read 57 tok/s at 18:00 and 83 tok/s at 21:20 with the same command.
A "win" over a baseline taken hours earlier was a measurement artifact. bench rows for a claim
must be interleaved engine/llama.cpp pairs taken minutes apart.

### Never run more threads than physical cores (9 Dec)
The pool's workers spin while waiting. bench.sh defaulted to nproc (32 on 16 cores): generation
fell from 12.8 to 5.3 tok/s. bench.sh now uses physical cores and the engine warns.

### A variable initialized from itself compiled silently (9 Dec)
`size_t budget = budget;` ignored --ram-budget whenever the stack happened to hold 0, which turned
the SSD cache off without a word. -Winit-self -Wuninitialized are now in the Makefile.

### Exactness survives batching if each row's arithmetic is unchanged (9 Dec)
The multi-token kernels (dotn: one weight row, 1-4 token rows) keep each row's exact instruction
sequence, so batched prefill, MTP verification and single-token decode give bit-identical rows.
This is what makes MTP-on output identical to MTP-off. A future GEMM for prefill may change the
order; it must then be limited to prompt batches and checked with check-full, not bit-identity.

### Threads: one per physical core (9 Dec)
32 SMT threads with the spin-barrier pool: 4.3 tok/s. 16 threads, one per core: 12.0 tok/s.
SMT siblings fight over the same load ports, and every barrier waits for the slowest of them.
The default is now the physical cores in the affinity mask.

### O_DIRECT needs 4 KB-aligned buffers (9 Dec)
The n-gram direct reads failed with EINVAL because qw_alloc aligned to 64 bytes. qw_alloc now aligns every
buffer to 4096 bytes.

### Benchmark prompts must be natural text (9 Dec)
The first bench prompt was repetitive and gave a 99.9% expert hit rate at 16G and 92% at 8G. A real
document gives 70.6% at 8G. bench/prompt.txt is now a 494-token document plus a question.
Rows marked "old repetitive bench prompt" are not comparable with later rows.

### Prefetch does not pay on a fast NVMe (9 Dec)
About 39% of predicted experts were used, rising to 52% when the SSD is capped at 1 GB/s. Wasted
reads cost more than the overlap gains at 3.5 GB/s, and the gain is zero at 1-2 GB/s because the SSD
is already saturated. Prefetch is off by default. Revisit with the tuner (M9) and MTP (M7), which
cuts reads.


### Greedy-identical output is not achievable or meaningful for this model (9 Dec)
The spec asks for the same 256 greedy tokens as llama.cpp. Measured:

- llama.cpp against itself, changing only the weight layout (`use_extra_bufts=false`, so Q4_K
  experts in layers 8-31 are not repacked to q4_K_8x8): different text on prompt 01 ("Hello!" vs
  "Hey!"), last-layer worst cosine 0.854, prompt argmax 25/29.
- The engine against the default reference: last-layer worst cosine 0.86-0.93, prompt argmax 27-28/29.
- A difference of 1e-7 at layer 0 (one ulp in one f32 accumulation) already shows as router flips
  by layer 3. Q8 activation quantization turns ulps into whole rounding steps; top-8 routing turns
  those into different experts. The model is chaotic to the last bit.

Bit-identical output would need llama.cpp's exact kernels for every path it takes: tinyBLAS
(llamafile sgemm) for batched F32/Q8_0 matmuls, the repacked q4_K_8x8 GEMM/GEMV, flash attention,
and ggml's vector exp. It would also forbid any later speed work that changes operation order.

**Criterion used instead** (tools/check_full.sh, `make check-full`): teacher forcing. Feed the
reference's own greedy continuation and count how often the engine's argmax predicts the next
token. Pass when the engine's agreement over all 20 prompts is no worse than llama.cpp's own
agreement (plain vs repacked weights) minus 1 point. Plus the strict per-block test
(tests/test_blocks.c): each block on llama.cpp's inputs must match to cosine >= 0.99999.

### Cheap exactness wins worth keeping (9 Dec)
Copying ggml's numerics where it costs nothing cut layer-0 error from ~1e-3 to ~1e-7:
- `ggml_v_expf` (ARM optimized-routines exp) for silu, swiglu and softmax, in blocks of 8 with a
  libm tail, exactly as ggml's AVX2 path; scalar twin uses fmaf and is bit-identical.
- `ggml_vec_dot_f32` order: 4 accumulators of 8 over steps of 32, fixed reduction tree.
- DeltaNet update with fused multiply-add (`ggml_vec_mad_f32`).
- Sigmoid and softplus stay libm (`1/(1+expf(-x))`, `log1pf(expf(x))` above 20), as in ggml.

### Debugging method that worked (9 Dec)
1. `tests/test_blocks.c` runs one block on the reference's input and compares with the
   reference's output. This separates "block is wrong" from "error carried in". All blocks
   matched, which pointed at numeric drift rather than a bug.
2. `refdump --names 'REGEX'` dumps every intermediate of a layer; the engine taps use the same
   names, so the first differing op is found directly.
3. `refdump --teacher` and `qwen4 run --teacher` measure next-token agreement the same way on both sides.

### Smaller bugs found (9 Dec)
- Tokenizer: a macro `FLAGS(++pos)` evaluated its argument twice, so a space after punctuation
  became its own token. Helpers that take `++pos` must be functions.
- refdump teacher mode read token ids one byte per int: read bytes, then copy.
- HF_HOME on the dev box points to a read-only path; set `HF_HOME=$HOME/.cache/hf`.
- The Unsloth repo has no plain Q4_K_M file; `--include "*Q4_K_M*"` also matches MTP files.
