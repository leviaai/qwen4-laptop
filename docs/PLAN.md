# Plan to v1

The ordered steps from where the project is now (10 Dec 2026) to the v1 release in docs/SPEC.md. Do them in
order: each step ends with an exit check, and the next step builds on it. Record results and lessons in
docs/PROGRESS.md as usual.

**Where things stand (11 Dec).** M0-M7 are done; `v0.9.1-linux` is the last full release (`main`). Steps 1-3
are done, step 5 mostly, step 6 as far as the laptop numbers lead. Everything newer is on `windows-port` and
in the pre-release `v0.10.0-rc3` (Windows and Linux): check-full passes on Windows, and on the test laptop the
engine runs at ~6 tok/s on the bench and 4.3-5.5 in chat at 8 GB, against llama.cpp's 3.2-3.5. Still missing
for v1:
- An 8 GB machine (step 5 item 5 or step 7), battery and sustained runs.
- The installer on a clean machine (step 7).
- Merging `windows-port` into `main` and the v1 release.

**Machines.**

| Machine | Used for |
|---|---|
| Test laptop: i5-1335U (2 performance + 8 efficiency cores), 16 GB, internal NVMe, Windows 11 Home, plus WSL | Steps 1-2 (building and testing the Windows port) and step 5 (Windows with the model) |
| USB drive on the laptop | Holds the GGUF and reference data; doubles as a real slow disk |
| A rented Linux box with 64 GB RAM, for about half a day | Step 3: the llama.cpp reference files, and checking and merging `review-fixes` |
| Linux mini PC (later) | Real-Linux speed numbers; if it has 8 GB, the minimum tier |
| GitHub Actions | Linux and Windows builds and model-free tests on every push |

---

## Step 1. Windows port (no model needed)

**Done 10 Dec** on `windows-port`, CI green (docs/PROGRESS.md). What needs the model moves to step 5. The build
makes `qwen4.exe` and needs no CMake. Defender is handled by install.ps1's exclusion hint, not by `doctor`.

On a branch `windows-port`, made from `review-fixes`.

1. **`src/platform_win.c`**, implementing `platform.h`:
   - **Disk reads:** expert and n-gram reads use `CreateFileW` with `FILE_FLAG_NO_BUFFERING`. Offsets, sizes
     and buffers must be sector-aligned; the buffers already are, so check the offsets in experts.bin and
     ngram.bin. The backbone is mapped with `CreateFileMapping`/`MapViewOfFile`.
   - **Threads:** Win32 threads and the worker pool. Sleeping uses a high-resolution waitable timer for
     `qw_sleep_until`, and timing uses `QueryPerformanceCounter`.
   - **Ctrl-C:** `SetConsoleCtrlHandler`, with the same behaviour as Linux: stop the answer, exit at the
     prompt, a second Ctrl-C ends the process.
   - **Console text:** input is read as UTF-16 (`ReadConsoleW`) and converted to UTF-8, and the output code
     page is set to UTF-8.
   - **Memory:** `GlobalMemoryStatusEx`. Check the commit limit too: Windows reserves page-file space for every
     allocation, so a large cache can fail at startup on a machine with a small page file. Give a clear error.
   - **Cores:** `GetLogicalProcessorInformationEx` tells performance cores from efficiency cores. Opt the
     process out of power throttling (`SetProcessInformation`, `ProcessPowerThrottling`), so Windows does not
     move busy threads onto slow cores.
2. **Move the remaining Linux calls out of `main.c`** into the platform layer: `getrusage`, `statvfs`,
   `mkdir`, `HOME` and the `/proc` reads in `doctor`. The data folder becomes `%LOCALAPPDATA%\qwen4` on Windows.
   Paths are UTF-8 inside the engine and converted to UTF-16 for Windows calls, so paths with spaces or
   non-English letters work.
3. **Build:** `make windows` cross-compiles `qwen4-windows-x64.exe` with MinGW-w64 GCC from WSL or Linux. It
   stays C11 with the same compiler family, and needs no MSVC or CMake. Remove the CMake promise from the spec.
4. **Tests on Windows:** `test_kernels.exe` and `test_units.exe`. The Ctrl-C test in `test_units.c` uses
   `fork`, so it needs a Windows version using `CreateProcess` and `GenerateConsoleCtrlEvent`. The
   expert-cache test on a fake model then exercises the Windows disk code.
5. **CI:** the Ubuntu job also cross-builds the `.exe`. A `windows-latest` job then runs the two test
   programs. The sanitizer runs stay on Linux, since they don't work with MinGW.
6. **`install.ps1`**, the Windows counterpart of `install.sh`:
   - **Checks:** AVX2 + FMA, RAM, free space, and that the drive is an SSD (`Get-PhysicalDisk` MediaType).
   - **Two folders:** one for the download (can be a USB or second drive) and one for the model (must be the
     SSD).
   - **Downloads:** the `.exe` from Releases, and the GGUF from the pinned Hugging Face commit, resumable.
     SHA-256 checked with `Get-FileHash`.
   - **Python:** found with `py` or `python`. The Microsoft Store placeholder does not count. If missing, it
     prints the `winget install Python.Python.3.12` command.
   - **Finish:** repack, then `qwen4 doctor`. Suggest a Defender exclusion for the model folder.
7. **`doctor` on Windows:** CPU, RAM, measured disk speed with unbuffered reads, and Defender status.

**Exit:** CI is green on Ubuntu and Windows. `qwen4.exe --version` and `qwen4.exe doctor` run on the laptop.

## Step 2. Basic self-tuner (no model needed to write it; tuned in step 5)

**Done 10 Dec** on `windows-port`: `qwen4 tune`, `--no-tune`, tune.json (docs/PROGRESS.md). The thread half is
tested on the laptop. The MTP and prefetch half runs only with the model, so step 5 checks it.

`src/tuner.c`. It runs on first start or with `--retune`, and writes `tune.json` in the data folder. It chooses:
- **Math threads:** times a fixed matrix workload at several thread counts. On hybrid CPUs it compares
  performance cores alone against all cores.
- **Expert cache size:** free RAM minus everything else and a margin (1 GB on Linux, 1.5 GB on Windows, down from 2 GB on 11 Dec).
- **MTP draft length (0-3):** a short generation run at each setting. MTP costs speed on slow disks: at 1 GB/s,
  3 drafts were 17% slower than none.
- **Prefetch:** on only if a short run is faster with it.

The rest of the spec's tuner list (I/O queue depth, prompt tile sizes, kernel path) waits for M8. Command-line
options still override `tune.json`.

**Exit:** it runs in under a minute on a fake model in the tests, and its file is read back on the next start.

## Step 3. Rented Linux box: reference files and `review-fixes` (about half a day)

A Claude Code session on the box does this step, working on `review-fixes`. The laptop's session stays on
`windows-port`. Push at least daily: whatever is only on the box is lost when it is destroyed.

**What to rent:**
- **CPU:** x86 with AVX2 + FMA, 16+ cores. The old dev box was an AMD EPYC 7282.
- **RAM:** 64 GB, so llama.cpp holds the whole model and the 16G rows fit.
- **Disk:** 250 GB or more of local NVMe that reads at 2 GB/s or more in the spec's `fio` check. Network disks
  make the speed rows meaningless.
- **GPU:** not needed. Any GPU the offer comes with goes unused.

**vast.ai works**: the old dev box was one, and `--ram-budget` and `--io-limit` exist because its containers
cannot cap memory or disk speed themselves. On vast.ai:
- **Offer filters:**
  - CPU RAM >= 64 GB and CPU cores >= 16
  - disk space >= 250 GB, disk bandwidth >= 2000 MB/s
  - download >= 500 Mbps (36 GB to fetch), reliability >= 98%
- **Hosts split cores and RAM between renters:** on a multi-GPU host you get your share. Check that the
  offer's RAM and cores are what you get.
- **Image:** a plain Ubuntu 22.04 or 24.04 image with SSH access. Add your SSH public key in Account first.
- **Disk size:** set it when renting. It cannot grow later.

**Set up** (about 30 minutes; the downloads and builds then run on their own):
1. **Check the box** with the spec's Step 1 commands (CPU flags, `df -h`, `fio`). If `fio` is far below
   2 GB/s, destroy the box and rent another before spending time on it.
2. **A normal user:** vast.ai logs you in as root, and Claude Code's unattended mode refuses to run as root.
   Run `adduser dev`, give it sudo, and work as `dev`. Also install `tmux`, `git`, `build-essential`,
   `cmake` and `python3`, and run `export HF_HOME=$HOME/.cache/hf`.
3. **GitHub:**
   - **Token:** on github.com as **leviaai**, make a fine-grained personal access token for
     `leviaai/qwen4-laptop` only. It needs "Contents: read and write", which also covers releases.
   - **On the box:** clone with that token, and set `git config user.name leviaai` and the leviaai email.
   - **Never log in as the other account on the box.**
   - **When the box is gone:** delete the token.
4. **CLAUDE.md:** copy it from the laptop with `scp`. It is not in the repo.
5. **Claude Code:** install it on the box, log in, and run it inside `tmux` so it survives SSH drops. First
   prompt: *"Read CLAUDE.md, docs/PROGRESS.md, and docs/PLAN.md from branch windows-port (`git show
   origin/windows-port:docs/PLAN.md`). Do plan step 3 on branch review-fixes, in order, and push after each
   finished part. Ask me before merging into main or releasing."*
6. **llama.cpp:** build it at commit 279ba5e (tests/ref_small/llama_commit.txt).
7. **The model:** download the GGUF from the pinned commit, check it against tests/ref_small/model_sha256.txt,
   and repack it.

**Reference files** (the full ones were on the deleted vast.ai box; the repo keeps only the small ones):
8. **`base.kld`** (5 GB): `llama-perplexity --kl-divergence-base` on wikitext-2, 40 chunks
   (command in docs/PROGRESS.md).
9. **The full single-token floor:** `floor_ub1.log` for 40 chunks, which the repo lacks. Commit it to
   tests/ref_small/kld/; it is a small text file.
10. **The full reference dumps** for all 20 prompts (`tools/dump_reference.sh`, several GB), for the 40-layer
    block check in `make test`.

**Finish `review-fixes`:**
11. **`make test`** with the model and the full dumps: every block of all 40 layers, and the tokenizer on all
    20 prompts.
12. **`make check-full`.**
13. **Benchmark rows** in bench/results.csv at `--ram-budget 8G` and `16G`, with llama.cpp in the same window.
14. **Measure again** what the review found overstated, all back to back on this box, and correct the README
    table:
    - The MTP hit rates, with each expert now counted once.
    - The slow-disk rows, with the sleeping throttle, at `--io-limit 2G` and `1G`.
    - Re-check the "use `--no-mtp` on slow disks" advice against the new rows.

    The old rows came from a box that no longer exists, so they cannot be mixed with new ones.
15. **Merge** `review-fixes` into `main`. Release `v0.9.1-linux`, built from a clean `git archive`
    (`make release`), and point `install.sh` at it.
16. **Before destroying the box:** copy `base.kld` and the dumps to the laptop's USB drive with `scp`, check
    everything is pushed, destroy the box (stopping it still costs money), and delete the GitHub token.

**Exit:** check-full passes; the 8G and 16G rows are recorded; the README numbers are measured; `main` is
updated; the laptop's USB drive holds `base.kld` and the dumps.

## Step 4. Prepare the laptop (owner)

1. **Free space on C:** at least 40 GB free (17 GB today), for the 35 GB packed model and builds. The 36 GB GGUF,
   `base.kld` and the dumps stay on the USB drive.
2. **Python:** already there (Anaconda Python 3.12, found by install.ps1 through `py -3`). Nothing to do.
3. **Settings:** power mode "Best performance" while measuring. Leave Defender as it is, since step 5 measures
   with and without an exclusion.

The MinGW-w64 cross-compiler in WSL is already installed (10 Dec).

## Step 5. Windows on the laptop: correctness, then speed

**Status (10 Dec):** items 1, 2 and 4 done; 3 done except battery, a Defender exclusion and the USB drive
(deferred by the owner); 5 not started; 6 done (the tuner measures only threads and MTP 3 against off,
in 60 s here). Engine at 8G: 5.6 tok/s against llama.cpp's 3.2-3.5 with no limit; details in PROGRESS.md.
**Update (11 Dec):** check-full passes on Windows; every laptop number was measured with Defender on (no
exclusion tested, by the owner's choice). Still open: item 5 (8 GB), battery, sustained runs, the USB drive.

Rebase `windows-port` on the new `main` first.
1. **Install for real** with `install.ps1`: the download goes to the USB drive and the model to C:. Also test
   stopping it with Ctrl-C and resuming, and a disk that fills up partway.
2. **Correctness:** run the same scripts as Linux from Git Bash with `qwen4.exe`:
   - `golden_small` and the 40-layer block check, then `check-full`.
   - Windows must give the same teacher-forcing and KLD results as Linux (WSL on the same files).
3. **Speed:** every row goes into bench/results.csv, with the machine named.
   - The auto budget with a normal desktop and a browser open. Record the budget it picks, the hit rate,
     MB/token and the speed.
   - `--ram-budget 8G`.
   - Threads: 2, 4, 6, 8, 10, 12, and performance cores only.
   - MTP drafts 0-3.
   - 5+ minutes sustained, on battery and on the charger, to measure throttling.
   - With and without a Defender exclusion for the model folder.
   - From the USB drive, as a real slow disk.
4. **llama.cpp on the same laptop**, the v1 comparison. Build llama.cpp for Windows at the same commit and run
   `llama-bench -p 512 -n 256`. For a fair run its GGUF must be on the internal SSD too, so move the packed model
   to the USB drive for the duration.
5. **An 8 GB machine without new hardware:** set msconfig → Boot → Advanced options → Maximum memory to 8192 MB
   and reboot. Run the engine (auto budget) and llama.cpp, then remove the limit.
6. **Set the tuner's rules** from these numbers. Check that its choices on this laptop match the best measured
   settings.

**Exit:** check-full passes on Windows, and the laptop rows exist at 16 GB and simulated 8 GB, next to
llama.cpp. The tuner picks the measured best settings.

## Step 6. M8 speed work, guided by step 5

**Status (10 Dec):** started. Done: vector sigmoid (MinGW expf was 14 ms/token), expert slots sized per
blob size. The laptop profile at 8G is now SSD wait ~80-90 ms, backbone ~70 ms, expert math ~28 ms per
token, and ~32 s to the first token of a 494-token prompt. The SSD is at its 1.38 GB/s ceiling during
waits; prefetch and more I/O threads do not help.

Do only what the laptop numbers show is needed for the v1 bar, which is faster than llama.cpp at 16 GB and on
an 8 GB machine. Likely candidates:
- **Prompt processing:** a tiled integer matrix-multiply for prompts. It is 25% behind llama.cpp on the
  server.
- **`kernels_avxvnni.c`:** int8 dot products behind the CPUID check, with scalar twins and tests. This laptop
  has AVX-VNNI, so it is the first machine that can test this path.
- **Thread placement:** pin math threads to performance cores if the thread sweep shows the efficiency cores
  hold them back.

Each change needs check-full to pass and benchmark rows before it is merged.

**Status (11 Dec, afternoon):** overlapping SSD reads measured with a perfect predictor (a replayed trace):
+20-25% at best, and only if the guesses are a whole layer early and nearly always right; realistic
guessers lose. Not built. Found and fixed: the warm start kept the previous topic's experts (after a chat,
bench 4.7 -> 6.25 tok/s at 8G). Windows auto-budget margin 2 -> 1.5 GB. Real-use finding: with a normal
desktop open only ~7 GB is free on the 16 GB laptop, giving a ~5 GB budget and ~3 tok/s; the README says so.

**Status (11 Dec, overnight):** done and checked (check-full PASS on 39fa046): 512-token prompt batches,
vector exp for the draft confidence, cache without the admission rule, AVX-VNNI for Q8_0, token embeddings
through a file mapping, an IQ4_NL copy of the output matrix for MTP drafts. Laptop, 8G: 6.1-6.2 tok/s
(1000 tokens: 5.27 -> 5.79 tok/s against e28f1a6), 10G: 6.7; llama.cpp 3.2-3.5. Measured and dropped:
prefetch from three guess points, matmul task splits, more drafts. The SSD (1.35 GB/s at any queue depth)
and RAM bandwidth (~23 GB/s in use) are both near their limits; the remaining lever is overlapping the two
(a token-wavefront schedule), a larger change. See docs/PROGRESS.md "Overnight speed work".

**Next (11 Dec, late):** docs/PERF_PLAN.md is the detailed plan for the rest of this step: what was
checked and dropped, the order, the gates, time and expected speed.

**Exit:** the v1 speed bar is met on the laptop, or the gap is measured and written down in the README.

## Step 7. More machines

1. **Linux mini PC:** install with `install.sh`, then run doctor, the tuner and the benchmarks. If it has 16 GB
   or more, take `--ram-budget 16G` rows on real hardware. If it has 8 GB, it is the real minimum-tier test.
2. **A clean Windows machine** for the installer end to end. Windows 11 Home has no Sandbox, so use a new local
   user account on the laptop or a cloud Windows VM with a local NVMe disk (an AWS "d" instance type).
3. **A SATA SSD and a disk with full-disk encryption** (LUKS on Linux, BitLocker on Windows): unbuffered reads
   work, and the installer's SSD check handles them.
4. **Memory pressure:** start a chat, then use up RAM with another program. The engine must slow down or stop
   with a clear message, not freeze the machine.

## Step 8. Release v1.0.0

1. Merge `windows-port` into `main` after check-full and benchmark rows.
2. **Build:** the Linux binary from a clean `git archive` in WSL (`make release`) and the Windows `.exe` with
   `make windows`, then SHA256SUMS over all files.
3. **GitHub Release `v1.0.0`** with `qwen4-linux-x64`, `qwen4-windows-x64.exe`, `repack.py`, `gguflib.py`
   and SHA256SUMS. Point `install.sh` and `install.ps1` at the tag.
4. **README:**
   - Windows install (`irm .../install.ps1 | iex`).
   - The measured speed per tier (laptop, mini PC, minimum tier), next to llama.cpp.
   - A SmartScreen note: the `.exe` is unsigned in v1.
5. **Repo description:** "Linux or Windows" instead of "x86 Linux machine".
6. **Final check:** a fresh machine goes from one command to a chat answer with no manual steps (spec M10).

---

## Owner decisions still open
- How much of M8 must be in v1 (decide after step 5's numbers).
- Code signing for the Windows `.exe` (spec: later).

## Housekeeping
- Push to GitHub at least daily. Never push the local `backup/*` branches: they hold the old history.
- On any new machine, set `git config user.name` and `user.email` before the first commit. Copy CLAUDE.md by
  hand: it is not in the repo.
- Delete the old private repo on the other account once v1 is out.
