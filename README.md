# qwen4-laptop

A single-purpose C engine that runs **Qwen4-35B-A3B** on an ordinary x86 Linux machine with 8 GB of RAM
and an SSD. Only the 3 GB backbone has to stay in RAM. The experts (21 GB) and the n-gram table (12 GB) are read from the SSD as each token
needs them, through a RAM cache sized to the machine.

**Status: v0.9, Linux only, a preview.** Windows, the self-tuner, MTP and kernel tuning come in v1.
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
qwen4 chat                                   # terminal chat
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
| llama.cpp, whole model in RAM | 57.3 | 10.3 | – | – |
| qwen4, whole model in RAM | 30.7 | 11.3 | – | – |
| qwen4, `--ram-budget 8G` | 27.6 | 8.7 | 70.6% | 187 |
| qwen4, 8G, SSD capped at 2 GB/s | 14.9 | 6.2 | 70.6% | 187 |
| qwen4, 8G, SSD capped at 1 GB/s | 8.5 | 4.3 | 70.6% | 187 |

These are server numbers. A server has much more memory bandwidth than a laptop.
Measurements on real 8 GB and 16 GB laptops are still to come. Prompt processing is about half
llama.cpp's speed for now, and making it faster is planned for v1.

## Correctness

The engine is checked against llama.cpp running the same GGUF.
- Every layer matches llama.cpp on llama.cpp's own inputs: cosine ≥ 0.99999, with the same top-8 experts.
- On 6,601 tokens across 22 prompts, the engine and llama.cpp predict the same next token about as often as
  llama.cpp agrees with its own repacked copy.
- Perplexity on wikitext-2 is within 0.3% of llama.cpp's.

KL divergence is still about 1.4× llama.cpp's noise floor, and this is being worked on.
Details are in [docs/PROGRESS.md](docs/PROGRESS.md).

## Build from source

```bash
make            # ./qwen4 (gcc or clang, C11, no dependencies)
make test       # kernel tests, tokenizer, golden layers
make release    # dist/qwen4-linux-x64, fully static
python3 tools/repack.py SPLIT1.gguf SPLIT2.gguf ~/.qwen4/model
```

## License

The engine is under Apache 2.0 (see LICENSE). Qwen4-35B-A3B is released by the Qwen team under Apache 2.0.
The installer downloads the GGUF from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
and repacks it on your machine, so this repository does not redistribute any weights.
