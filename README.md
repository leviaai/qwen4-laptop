# qwen4-laptop

A single-purpose C engine that runs **Qwen4-35B-A3B** on an ordinary x86 laptop or PC (Linux or Windows) with
8 GB of RAM and an SSD. Only the 3 GB backbone has to stay in RAM. The experts (21 GB) and the n-gram table (12 GB) are read from the SSD as each token
needs them, through a RAM cache sized to the machine.

**Status: pre-release v0.10.0-rc4, for testing.** Windows and Linux builds, the self-tuner and the laptop speed work.
Checked with the model on a Linux server and on one Windows laptop (i5-1335U, 16 GB): the output matches llama.cpp
within its own noise. Not yet measured: an 8 GB machine, battery power, long sustained runs. The last full release is
v0.9.1-linux.
See [docs/PROGRESS.md](docs/PROGRESS.md) for what is done, how it is checked and the open problems, and
[docs/PLAN.md](docs/PLAN.md) for the steps to v1.

## Install

Windows 10 (1903 or newer) or 11, in PowerShell (pre-release v0.10.0-rc4):
```powershell
irm https://raw.githubusercontent.com/leviaai/qwen4-laptop/v0.10.0-rc4/install.ps1 | iex
```

Linux (pre-release v0.10.0-rc4):
```bash
curl -fsSL https://raw.githubusercontent.com/leviaai/qwen4-laptop/v0.10.0-rc4/install.sh | bash
```
On Windows the download can go to another drive, such as a USB disk (`$env:QWEN4_DOWNLOAD = "D:\qwen4-download"`
before running it): only the 35 GB model has to be on the SSD. Repacking needs Python 3 (`winget install Python.Python.3.12`).

The installer:
1. checks the CPU (AVX2 + FMA), RAM (8 GB minimum), free disk and that the drive is an SSD;
2. downloads the engine from GitHub Releases and checks its SHA-256;
3. downloads the model (Unsloth's `UD-Q4_K_M` GGUF, ~36 GB, resumable, SHA-256 checked) and repacks it
   for the engine with `tools/repack.py`. This needs `python3` and ~75 GB free while it runs. The GGUF is deleted
   afterwards, leaving 35 GB;
4. runs `qwen4 doctor` and prints the command to start.

Everything goes in `~/.qwen4` on Linux and `%LOCALAPPDATA%\qwen4` on Windows (set `QWEN4_HOME` to use another drive).

## Use

```bash
qwen4 chat                                   # terminal chat (Ctrl-C stops an answer)
qwen4 run -p "Explain RAID 5 in two lines"   # one-shot prompt
qwen4 doctor                                 # can this machine run it, and how
qwen4 bench                                  # 512-token prompt + 256 generated tokens
qwen4 tune                                   # measure this machine again (e.g. after a RAM upgrade)
```

The first `chat`, `run` or `bench` measures the machine once: the thread count (a few seconds), then, with
the model loaded, whether MTP drafts (3, or off) pay with your disk and RAM (a few minutes on a laptop that
streams experts from its SSD). The results are kept in `tune.json` in the cache folder (`~/.cache/qwen4`, or
`%LOCALAPPDATA%\qwen4\cache` on Windows), one per RAM budget, and used from then on. `--no-tune` uses the built-in defaults instead.

Useful options: `--ram-budget 8G` caps all memory the engine uses. Without it, the engine keeps the whole model memory-mapped
if it fits in free RAM, and otherwise streams from the SSD within free RAM minus 1 GB (1.5 GB on Windows). Other options: `-t N` for threads
(default: measured), `--no-mtp` / `--mtp-max N` (these skip the measurement), `--prefetch` (off by default: it has not paid on any SSD measured), `--effort off|low|high|xhigh` for reasoning effort (off by default), `--temp`, `--greedy`.
Run `qwen4 --help` for the rest.

## Getting the best speed

The engine keeps as many experts in RAM as it is allowed and reads the rest from the SSD for every token, so
**free RAM decides the speed** more than anything else. What to expect on the test laptop (i5-1335U, 16 GB,
NVMe, Windows 11, on the charger):

| Situation | Free RAM | Budget it picks | Chat | Benchmark |
|---|---|---|---|---|
| Browser, editor and WSL open | ~7 GB | ~5 GB | ~2.5-3 tok/s | ~3 tok/s |
| Big programs closed | ~10 GB | ~8.5 GB | ~4.3-5.5 tok/s | ~6.5 tok/s |
| llama.cpp, same laptop, for comparison | | | | 3.2-3.5 tok/s |

An 8 GB laptop has not been measured yet. It will have much less RAM free, so expect it to be slower.

1. **Close big programs before you start:** browsers, editors, games, virtual machines. On Windows, if you use
   WSL, `wsl --shutdown` frees about 1 GB. Each GB freed goes to the expert cache, worth about 5% speed on the
   test laptop. `qwen4 doctor` shows the budget the engine would use right now.
2. **Plug in the charger.** Battery speed has not been measured.
3. **Keep the screen on** (any brightness) during long answers. With the screen off, Windows caps this laptop's CPU
   at about 1 GHz, which halves the speed.
4. **Stay in one chat.** The first answer after starting is the slowest, because the cache is still filling; it
   speeds up over the next few answers. Short answers and changes of topic are slower than long answers on one
   topic.
5. **Let it tune once.** The first run on a new RAM budget spends a few minutes measuring what works best on your
   machine (`qwen4 tune` to redo it, for example after a RAM upgrade).
6. **Keep the model on an internal SSD.** USB drives and SATA SSDs are slower; `qwen4 doctor` measures the drive.
7. **Forcing a bigger budget** (`--ram-budget 10G`) works when the other programs are idle: Windows compresses
   them to make room. If the whole system starts to swap, it gets much slower instead, so go back to the
   automatic budget.
8. **Reasoning effort** (`--effort low|high`) makes the model think before it answers: better on maths and logic,
   but longer to the answer. The default is off.
9. **Antivirus:** every number here was measured with Windows Defender on and no exclusion; none is needed.

## Requirements

| | Minimum | Better |
|---|---|---|
| CPU | x86-64 with AVX2 + FMA (Intel Haswell 2013+, AMD Zen 2017+) | 4+ cores |
| RAM | 8 GB | 16 GB+ |
| Disk | SSD, ~75 GB free during install, 35 GB after | NVMe |
| OS | Linux x86-64 (any distro: the binary is static); Windows 10 1903+ or 11 (pre-release v0.10.0-rc4) | |

Hard disks and slow eMMC are not supported. `qwen4 doctor` measures your drive.

## Measured speed

On a rented server (AMD Ryzen Threadripper PRO 3955WX, 16 threads, NVMe), from
[bench/results.csv](bench/results.csv). All rows were measured back to back on 10 Dec. llama.cpp ran at the start,
middle and end and stayed within 3% (prompt 111.5-114.6 tok/s, generation 15.8-16.0 tok/s).
Each qwen4 row is one run.

| Setup | Prompt tok/s | Generation tok/s | Expert cache hit | SSD MB/token |
|---|---|---|---|---|
| llama.cpp, whole model in RAM (mean of 3) | 112.5 | 15.9 | – | – |
| qwen4, whole model in RAM, `--no-mtp` | 84.0 | 16.8 | – | – |
| qwen4, whole model in RAM, MTP (default) | 78.9 | 22.0 | – | – |
| qwen4, `--ram-budget 16G`, MTP | 60.5 | 19.6 | 91.5% | 45 |
| qwen4, `--ram-budget 16G`, `--no-mtp` | 63.4 | 14.6 | 93.3% | 42 |
| qwen4, `--ram-budget 8G`, MTP | 61.3 | 15.9 | 74.0% | 138 |
| qwen4, `--ram-budget 8G`, `--no-mtp` | 64.1 | 12.3 | 82.5% | 110 |
| qwen4, 8G, SSD capped at 2 GB/s, MTP | 25.8 | 9.9 | 74.0% | 138 |
| qwen4, 8G, SSD capped at 2 GB/s, `--no-mtp` | 26.7 | 10.0 | 82.5% | 110 |
| qwen4, 8G, SSD capped at 1 GB/s, MTP | 15.5 | 5.2 | 74.0% | 138 |
| qwen4, 8G, SSD capped at 1 GB/s, `--no-mtp` | 16.1 | 7.6 | 82.5% | 110 |

These are server numbers. A server has much more memory bandwidth than a laptop, and this server's disk
read 5.2 GB/s in `fio`, faster than the drive is rated for. The host may cache reads, so the uncapped 8G and 16G
rows may be optimistic. The capped rows are not affected.

On a laptop (ASUS Vivobook 16: Intel Core i5-1335U, 2 performance + 8 efficiency cores, 15.6 GB RAM, Micron
2400 NVMe reading 1.3-1.4 GB/s; Windows 11, on the charger, 8 threads), 11 Dec, same bench prompt
(~500 tokens, then 256 greedy tokens):

| Setup | Prompt tok/s | Generation tok/s | Expert cache hit | SSD MB/token |
|---|---|---|---|---|
| llama.cpp, model memory-mapped (10 Dec) | 4.8-6.6 | 3.2-3.5 | – | – |
| qwen4, automatic budget (8.2 GB with 10 GB free, under the old 2 GB margin) | 18.0 | 6.0 | 77.1% | 122 |
| qwen4, `--ram-budget 8G` | 18.0-18.3 | 6.1-6.2 | 79.0% | 112 |
| qwen4, `--ram-budget 10G` | 18.1 | 6.7 | 87.2% | 68 |
| qwen4, `--ram-budget 8G`, 1000 greedy tokens of an essay | – | 5.8 | 84.0% | 94 |
| qwen4 v0.10.0-rc4 (expert cache adapts faster), `--ram-budget 8G`, 13 Dec | 20.7-21.0 | 6.6 | 81.3% | 100 |

- About 1.9-2x llama.cpp's generation speed on the same laptop (rc4; 1.8x for rc3), and 3x its prompt speed.
- Closing other programs is the biggest free speed-up: every GB of budget goes to the expert cache (8G -> 10G: +10%).
- On this laptop the SSD (~1.35 GB/s) and the RAM bandwidth are both near their limits; see docs/PROGRESS.md.
- Windows caps this laptop's CPU at about 1 GHz while the screen is off, which halves the speed. Leave the screen
  on (any brightness) for long unattended runs.
- Windows Defender real-time protection was on, with no exclusion, for every laptop number here.
- A chat is slower than the bench: answers are short and each new topic needs other experts. At 8 GB on this
  laptop expect about 4.3-5.5 tok/s. With a browser and editor open, free RAM can fall to ~7 GB, the
  automatic budget to ~5 GB and speed to ~3 tok/s; `qwen4 doctor` shows the budget it would use.
- Measurements on an 8 GB laptop are still to come.
- Generation is faster than llama.cpp: +6% without MTP, +38% with it.
- Prompt processing is about 25% slower than llama.cpp; a faster prompt path is planned.
- MTP drafts that are rejected still pull in their experts: the cache hit rate falls (82.5% -> 74.0% at 8G) and
  the SSD reads 25% more per token. That costs nothing at 2 GB/s, but on a slow disk (about 1 GB/s or less)
  MTP is 31% slower. The first-run measurement (`qwen4 tune`) turns it off there by itself; `--no-mtp` does the
  same by hand.
- Earlier versions of this table overstated the hit rate with MTP (81.5% at 8G). Each expert is now counted once.

## Correctness

The engine is checked against llama.cpp running the same GGUF.
- Every layer matches llama.cpp on llama.cpp's own inputs: cosine ≥ 0.99999, with the same top-8 experts.
- On 6,601 tokens across 22 prompts, the engine and llama.cpp predict the same next token about as often as
  llama.cpp agrees with its own repacked copy.
- Perplexity on wikitext-2 is within 0.4% of llama.cpp's (limit 0.5%).
- KL divergence on wikitext-2 is within the pass limits (at most 1.10× the noise floor). The floor is llama.cpp's
  own one-token-at-a-time run, which is how both it and the engine generate. On 40 chunks the engine is at 1.03× the
  floor's mean and 1.06× its 99th percentile, and picks the same top token 0.21 points more often.

Details are in [docs/PROGRESS.md](docs/PROGRESS.md).

## Build from source

```bash
make            # ./qwen4 (gcc or clang, C11, no dependencies)
make test       # kernel and unit tests; with the model also the tokenizer and golden layers
make asan       # the model-free tests under AddressSanitizer + UBSan (make tsan: ThreadSanitizer)
make release    # dist/qwen4-linux-x64, fully static
make windows    # qwen4.exe and its tests, cross-compiled with MinGW-w64 (apt install mingw-w64); make windows-test runs them
python3 tools/repack.py SPLIT1.gguf SPLIT2.gguf ~/.qwen4/model
```

## License

The engine is under Apache 2.0 (see LICENSE). Qwen4-35B-A3B is released by the Qwen team under Apache 2.0.
The installer downloads the GGUF from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
and repacks it on your machine, so this repository does not redistribute any weights.
