# qwen4-laptop

A single-purpose C engine that runs **Qwen4-35B-A3B** on an ordinary x86 Linux machine with 8 GB of RAM
and an SSD. Only the 3 GB backbone has to stay in RAM. The experts (21 GB) and the n-gram table (12 GB) are read from the SSD as each token
needs them, through a RAM cache sized to the machine.

**Status: v0.9, Linux only, a preview.** Windows, the self-tuner and kernel tuning (including faster prompt processing) come in v1.
See [docs/PROGRESS.md](docs/PROGRESS.md) for what is done, how it is checked and the open problems.

## Install

```bash
curl -fsSL https://raw.githubusercontent.com/leviaai/qwen4-laptop/main/install.sh | bash
```

The installer:
1. checks the CPU (AVX2 + FMA), RAM (8 GB minimum), free disk and that the drive is an SSD;
2. downloads the engine from GitHub Releases and checks its SHA-256;
3. downloads the model (Unsloth's `UD-Q4_K_M` GGUF, ~36 GB, resumable, SHA-256 checked) and repacks it
   for the engine with `tools/repack.py`. This needs `python3` and ~75 GB free while it runs. The GGUF is deleted
   afterwards, leaving 35 GB;
4. runs `qwen4 doctor` and prints the command to start.

Everything goes in `~/.qwen4` (set `QWEN4_HOME` to use another drive).

## Use

```bash
qwen4 chat                                   # terminal chat (Ctrl-C stops an answer)
qwen4 run -p "Explain RAID 5 in two lines"   # one-shot prompt
qwen4 doctor                                 # can this machine run it, and how
qwen4 bench                                  # 512-token prompt + 256 generated tokens
```

Useful options: `--ram-budget 8G` caps all memory the engine uses. Without it, the engine keeps the whole model memory-mapped
if it fits in free RAM, and otherwise streams from the SSD within free RAM minus 1 GB. Other options: `-t N` for threads
(default: physical cores), `--effort low|medium|high|off` for reasoning effort, `--temp`, `--greedy`.
Run `qwen4 --help` for the rest.

## Requirements

| | Minimum | Better |
|---|---|---|
| CPU | x86-64 with AVX2 + FMA (Intel Haswell 2013+, AMD Zen 2017+) | 4+ cores |
| RAM | 8 GB | 16 GB+ |
| Disk | SSD, ~75 GB free during install, 35 GB after | NVMe |
| OS | Linux x86-64 (any distro: the binary is static) | |

Hard disks and slow eMMC are not supported. `qwen4 doctor` measures your drive.

## Measured speed

On the dev box (AMD EPYC 7282, 16 threads, NVMe), from [bench/results.csv](bench/results.csv):

| Setup | Prompt tok/s | Generation tok/s | Expert cache hit | SSD MB/token |
|---|---|---|---|---|
| llama.cpp, whole model in RAM | 83.0 | 11.5 | – | – |
| qwen4, whole model in RAM, `--no-mtp` | 62.0 | 12.8 | – | – |
| qwen4, whole model in RAM, MTP (default) | 61.0 | 17.5 | – | – |
| qwen4, `--ram-budget 16G`, MTP | 41.1 | 15.5 | 94.0% | 45 |
| qwen4, `--ram-budget 8G`, MTP | 49.6 | 14.2 | 81.5% | 139 |
| qwen4, `--ram-budget 8G`, `--no-mtp` | 50.9 | 10.7 | 82.3% | 112 |
| qwen4, 8G, SSD capped at 2 GB/s, `--no-mtp` | 23.8 | 8.9 | 82.3% | 112 |
| qwen4, 8G, SSD capped at 1 GB/s, `--no-mtp` | 14.9 | 6.9 | 82.3% | 112 |

The first three rows were measured back to back; the shared server's speed varies by up to 30%
over an hour, so rows taken at different times are only roughly comparable.

These are server numbers. A server has much more memory bandwidth than a laptop.
Measurements on real 8 GB and 16 GB laptops are still to come.
- Generation is faster than llama.cpp: +11% without MTP, +50% with it.
- Prompt processing is about 25% slower than llama.cpp; a faster prompt path is planned.
- On a slow disk (about 1 GB/s or less) MTP reads more experts than it saves: use `--no-mtp`.

## Correctness

The engine is checked against llama.cpp running the same GGUF.
- Every layer matches llama.cpp on llama.cpp's own inputs: cosine ≥ 0.99999, with the same top-8 experts.
- On 6,601 tokens across 22 prompts, the engine and llama.cpp predict the same next token about as often as
  llama.cpp agrees with its own repacked copy.
- Perplexity on wikitext-2 is within 0.3% of llama.cpp's.
- KL divergence on wikitext-2 is within the pass limits (at most 1.10× the noise floor). The floor is llama.cpp's
  own one-token-at-a-time run, which is how both it and the engine generate. On 8 chunks the engine is at 1.08× the
  floor's mean and 0.97× its 99th percentile, and picks the same top token 0.24 points less often.

Details are in [docs/PROGRESS.md](docs/PROGRESS.md).

## Build from source

```bash
make            # ./qwen4 (gcc or clang, C11, no dependencies)
make test       # kernel and unit tests; with the model also the tokenizer and golden layers
make asan       # the model-free tests under AddressSanitizer + UBSan (make tsan: ThreadSanitizer)
make release    # dist/qwen4-linux-x64, fully static
python3 tools/repack.py SPLIT1.gguf SPLIT2.gguf ~/.qwen4/model
```

## License

The engine is under Apache 2.0 (see LICENSE). Qwen4-35B-A3B is released by the Qwen team under Apache 2.0.
The installer downloads the GGUF from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
and repacks it on your machine, so this repository does not redistribute any weights.
