# Qwen4 Laptop Engine — v1 Spec and Build Instructions

9 Dec 2026

> Copied verbatim in content from the original spec. Facts confirmed or corrected
> in milestone M0 live in [FACTS.md](FACTS.md); where the two disagree, FACTS.md wins.

## Overview

The engine is a single-purpose C program that runs Qwen4-35B-A3B on an ordinary x86 laptop with 8 GB of RAM and an SSD. It supports one model and one instruction set (AVX2 + FMA). It keeps about 30 of the model's ~32 GB on the SSD and reads only what each token needs.

### v1 goals
- Run Qwen4-35B-A3B on most x86 laptops from roughly 2013 onward, minimum 8 GB RAM.
- Match the llama.cpp reference as closely as llama.cpp matches itself (see "Correctness testing"; identical greedy tokens was dropped on 9 Dec).
- Install with one command on Windows and Linux: engine from GitHub Releases, model from Hugging Face.
- Tune itself to each machine on first run.
- Generate faster than llama.cpp on the same laptop at 8 GB and 16 GB of RAM.

### v1 non-goals
- Other models, or other sizes of Qwen4.
- macOS, ARM, GPU or NPU (separate engines later).
- Image or video input (Qwen4 is multimodal; v1 is text only).
- Serving many users at once, or batching requests.
- Training or fine-tuning.
- The full 1M-token context. v1 caps context at 32K tokens.

## Target hardware

The minimum is an x86-64 CPU with AVX2 + FMA, 8 GB of RAM and about 40 GB free on an SSD, running Windows 10/11 or a recent Linux.

| Requirement | Minimum | Recommended |
|---|---|---|
| CPU | x86-64 with AVX2 + FMA (Intel Haswell 2013+, AMD Zen 2017+, Intel N100/N200) | 4+ cores; Intel 12th gen+ adds the AVX-VNNI fast path |
| RAM | 8 GB | 16 GB or more |
| Storage | ~40 GB free on an SSD | NVMe Gen3 or Gen4 |
| OS | Windows 10/11 x64, Linux x64 (glibc 2.31+) | Same |

Not supported in v1: CPUs without AVX2 (older Celeron and Pentium Silver), hard drives, and eMMC storage below ~300 MB/s. The engine checks for these at startup and exits with a clear message. A 4 GB RAM mode is an experiment, not a promise.

### Tiers to tune for

Speeds are estimates worked out from public reports of the same design on phones. They are not measurements and will be replaced by benchmark results.

| Tier | Example machines | Memory bandwidth | Storage | Est. generation speed |
|---|---|---|---|---|
| Minimum | Intel N100, Core i3, Ryzen 3; 8 GB | ~20–25 GB/s (single channel) | NVMe Gen3 (SATA works, slower) | ~3–5 tok/s (~1–2 on SATA) |
| Typical | Core i5-1335U, Ryzen 5 U-series; 16 GB | ~50–80 GB/s (dual channel) | NVMe Gen3/Gen4 | ~8–12 tok/s |
| High | H-series Core i7/i9, Ryzen 7/9; 32 GB+ | LPDDR5X | NVMe Gen4 | ~12–20 tok/s |

## Model facts and memory placement

Qwen4-35B-A3B fits the plan because almost all its bytes are read rarely: only the 2.2 GB backbone is touched on every token. The figures below come from launch coverage and one developer's report. Check each against the model's config.json and llama.cpp's Qwen4 code in milestone M0.

| Fact | Value | Source |
|---|---|---|
| Release | 4 Dec 2026, Apache 2.0 | noze.it tutorial |
| Parameters | 35B, plus a 20.5B n-gram embedding table | AlphaSignal |
| Active per token | 3B (model card) or ~3.8B (Hugging Face launch blog) | computingforgeeks |
| Layers | 40: 10 blocks of 3 Gated DeltaNet layers + 1 Qwen Sparse Attention layer | vLLM blog, Nikita Nosov |
| Experts | 256 per MoE layer, 8 active | Nikita Nosov |
| N-gram table | Engram-style hashed lookup, 16 rows read per token | AlphaSignal, Engram paper |
| Next-token guessing | Built-in MTP head | Unsloth guide |
| Context | 1M tokens native (v1 caps at 32K) | noze.it tutorial |
| llama.cpp support | Build b12969 or newer | noze.it tutorial |

### Where each part lives

Sizes are from Nikita Nosov's ~32 GB packing and will shift with the chosen quantization.

| Part | Size | Read per token | Lives in |
|---|---|---|---|
| Dense backbone (attention, DeltaNet, router, shared weights, embeddings) | ~2.2 GB | All of it | RAM, always |
| Routed experts | ~17 GB | 8 of 256 per layer, ~0.5 GB in total | SSD, with a RAM cache |
| N-gram table | ~12 GB | 16 rows of ~80 bytes | SSD, with a small page cache |
| DeltaNet state, sparse-attention KV cache, scratch | Under 1 GB at 32K context (to be measured) | All of it | RAM, always |

Per-token data flow: each token reads the whole backbone from RAM and about 0.5 GB of experts, mostly from the cache. Only cache misses and the 16 n-gram rows reach the SSD.

## Engine architecture

The engine is about 7–10k lines of C11. Around 90% is shared code, plus a thin platform layer per OS and a small set of math kernels chosen at startup.

### Components

| Component | Job |
|---|---|
| Loader | Reads manifest.json, memory-maps backbone.bin, opens experts.bin and ngram.bin for direct I/O |
| Tokenizer | Qwen BPE from tokenizer.json, plus the chat template |
| Layers | Gated DeltaNet layer, Qwen Sparse Attention layer, MoE router + expert FFN (SwiGLU), n-gram lookup, MTP head |
| Expert manager | RAM cache of experts, prefetch, direct SSD reads |
| Sampler | Greedy, temperature, top-k/top-p, repetition penalty |
| Tuner | Benchmarks the machine on first run, writes tune.json |
| Front end | Terminal chat and one-shot prompt. An OpenAI-compatible HTTP server is planned for v1.1 |

### Platform layer

One interface (platform.h), with two implementations:
- platform_linux.c: O_DIRECT reads through io_uring, with a pread thread pool as fallback (for containers that block io_uring), pthreads, sched_setaffinity, /proc/meminfo.
- platform_win.c: FILE_FLAG_NO_BUFFERING with overlapped I/O (IoRing on Windows 11 when available), Win32 threads, SetThreadGroupAffinity, GlobalMemoryStatusEx, CPU sets for telling performance cores from efficiency cores.

### Kernels and dispatch
- kernels_scalar.c: plain C reference for every kernel. Tests use it as ground truth.
- kernels_avx2.c: the baseline, built with -march=x86-64-v3 (AVX2, FMA, F16C).
- kernels_avxvnni.c: int8 dot products with AVX-VNNI, used only when CPUID reports it.
- main.c and the CPU check are built for plain x86-64. On a CPU without AVX2 the program prints a clear message instead of crashing with an illegal instruction.
- A function-pointer table is filled once at startup from CPUID.

### Numbers
- Weights: reuse llama.cpp's block quantization formats (for example Q4_K for experts, Q6_K or Q8_0 for sensitive backbone tensors), so repacking is a byte copy and results match the reference.
- Activations: quantized to int8 blocks per row for integer dot products; accumulation in int32 or fp32.
- DeltaNet state and attention softmax in fp32. The KV cache in fp16.

### Threads
- One persistent worker pool for math, pinned to performance cores first.
- One or two I/O threads, which can run on efficiency cores.
- No allocation while generating: every buffer is reserved at startup from the tuned budget.

## Packed model format

The repacker turns a Qwen4 GGUF into one folder of five files laid out for the engine's read pattern. The engine never parses GGUF at run time.

| File | Contents | Layout rule |
|---|---|---|
| manifest.json | Format version, source GGUF hash, tensor table (name, quant type, shape, file, offset, size), SHA-256 of each file | Read once at startup |
| backbone.bin | Every tensor except routed experts and the n-gram table, including the MTP head | Tensors 64-byte aligned; memory-mapped read-only |
| experts.bin | One blob per expert per layer: gate, up and down weights together | Each blob starts on a 4 KB boundary and is padded to a multiple of 4 KB; blob i = layer × 256 + expert, so its offset is computed, not looked up |
| ngram.bin | N-gram embedding rows, grouped by hash table | Rows never cross a 4 KB page |
| tokenizer.json | Tokenizer and chat template | Copied as is |

Rules:
- Little-endian only, with a format version in the manifest. The engine refuses an unknown version.
- One blob is one direct read. Gate, up and down sit together so a cache miss costs exactly one I/O.
- Quantization types are copied from the GGUF unchanged, so engine output can be compared against llama.cpp running the same file.

## Expert streaming and cache

The engine's speed depends on serving most expert reads from RAM and hiding the rest behind computation. Each token needs 320 experts (40 layers × 8), about 0.5 GB.

### Per-layer flow
1. The router picks 8 of 256 experts for the layer.
2. Experts already in the cache run straight away.
3. Misses go to the I/O threads as direct reads of whole 4 KB-aligned blobs.
4. Cached experts are computed while the misses load. Each miss runs as soon as it arrives.
5. Outputs are combined with the router weights.

### Cache policy
- A fixed pool of expert-sized slots, its size set by the tuner from free RAM.
- Not plain LRU. One token walks all 320 experts in a fixed order, so an LRU cache smaller than that hits 0% (Nikita Nosov measured exactly this). Use frequency counts with ageing, where a cold expert can never evict a frequently used one. Nikita reached 30% hits with a 2.75 GB budget; a laptop with 8–16 GB should do much better.
- Experts that stay hot across many tokens are pinned.
- Direct I/O bypasses the OS page cache, so the RAM budget stays exact and nothing is cached twice.

### Prefetch
- After layer L, run layer L+1's router on layer L's output and start reading its likely experts early. A wrong guess costs only a wasted read; the real choices are fetched on demand.
- Turned on or off by the tuner, since it only helps when the SSD has spare bandwidth.

### MTP (next-token guessing)
- Qwen4's MTP head guesses the next token. One pass then checks both tokens, reading each weight once for two tokens.
- An expert both tokens need is read from SSD once. Nikita reported 78.8% of guesses accepted, 41% fewer SSD reads and 50% faster generation, with identical output.
- Undoing a wrong guess: keep two DeltaNet state banks (Nikita used fp16) and switch which one is current. No copying, no extra RAM beyond the second bank.

### N-gram table
- 16 small row reads per token. Each is one 4 KB page read.
- A small LRU page cache (plain LRU is fine here) keeps common n-grams in RAM.
- The hash function must match the reference exactly; this is a test case of its own.

## Self-tuner

On first run the engine spends about 30–60 seconds measuring the machine, then saves the result to tune.json. `--retune` runs it again, for example after a RAM upgrade.

| Setting | How it is chosen |
|---|---|
| Math threads and core placement | Times a fixed matrix workload at several thread counts; on Intel hybrid CPUs, compares performance cores only against performance + efficiency cores |
| Expert cache size | Free RAM minus backbone, state, KV cache and a safety margin (1 GB on Linux, 1.5 GB on Windows; was 2 GB) |
| I/O threads and queue depth | Random 1–2 MB direct reads from experts.bin at several queue depths; keeps the smallest depth within 5% of the best |
| Prefetch | On only if a short generation run is faster with it |
| Tile sizes for prompt processing | Tries a few candidates sized to the L2 cache |
| MTP | On unless a short run is faster without it |
| Kernel path | AVX-VNNI if CPUID reports it, otherwise AVX2 |

The tuner also flags problems before the user waits for a slow first answer: a hard drive or slow eMMC (under ~300 MB/s random reads), under 8 GB of RAM, or less than the required free space.

## Correctness testing

No speed work is merged until the engine matches llama.cpp layer by layer on the test prompts. The reference is llama.cpp b12969+ running the same GGUF the model was repacked from.

### Reference dumps
- 20 fixed prompts: short chat, a 2K-token document, code, non-English text and a long repetitive prompt (to exercise MTP).
- llama.cpp's llama-eval-callback tool dumps intermediate tensors. Keep, for each prompt: embeddings, each layer's output, router top-8 indices and weights, n-gram rows fetched, final logits, MTP logits.
- Dumps are stored outside Git (several GB). A small subset (first 2 layers, 2 prompts) is kept in the repo for CI.

### Pass criteria (revised 9 Dec)

| Check | Pass |
|---|---|
| Each block, given llama.cpp's own inputs (`make test`) | Cosine similarity ≥ 0.99999; same top-8 experts on every position |
| Tokenizer (`make test`) | Same token ids on all 20 prompts |
| N-gram hashes and rows | Bit-exact |
| Teacher-forced next-token agreement, ~6.6k tokens (`make check-full`) | ≥ floor − 1 point; floor = llama.cpp with plain (--no-repack) weights |
| KL divergence vs llama.cpp's logits, wikitext-2, 40 × 512 (`make check-full`) | Mean and 99th percentile ≤ 1.10 × floor; same top token ≥ floor − 0.5 points; floor = llama.cpp evaluating one token at a time (`-b 512 -ub 1`) |
| Perplexity on the same text (`make check-full`) | Within 0.5% of llama.cpp's |
| MTP on vs off | Identical output tokens |
| Batched prefill vs one token at a time | Identical output tokens |

Why not identical greedy tokens: this model amplifies rounding differences (a 1e-7 change in layer 0
changes expert choices by layer 3), and llama.cpp itself fails the test against its own repacked
copy. Matching bit for bit would mean copying every llama.cpp kernel and would block all speed work.

Why the KLD floor is llama.cpp's single-token run: the reference logits come from llama.cpp's
batched (ubatch 512) kernels. Generation, in llama.cpp and in the engine, evaluates one token at a
time, and llama.cpp's own single-token path is about 1.5x further from its batched logits than its
batched path with plain weights is (mean KLD 0.0268 vs 0.0179 on 8 chunks). A batched floor would
fail llama.cpp's own generation path; the single-token floor compares like with like.
| Integer kernels vs scalar reference | Bit-exact |
| Float kernels vs scalar reference | Max relative error ≤ 1e-5 |

### Continuous integration
GitHub Actions builds on Ubuntu and Windows for every push. It runs the kernel unit tests and the 2-layer golden test. Full-model tests run on the dev box before each merge (`make check-full`).

## Benchmark protocol

Every result is measured the same way on every machine and reported next to llama.cpp on the same machine. The v1 bar: faster generation than llama.cpp at both 8 GB and 16 GB RAM caps.

### What to measure
- Prompt processing speed: a 512-token prompt, in tok/s.
- Generation speed: 256 tokens, greedy, in tok/s, cold (first run after boot or cache drop) and warm.
- Time to first token.
- Peak resident memory.
- SSD bytes read per generated token, and expert cache hit rate.
- MTP acceptance rate.
- Sustained speed over 5 minutes, to catch laptop thermal throttling.

### Simulating smaller machines on the dev box

```
# vast.ai containers cannot use cgroups or systemd-run, so the engine
# enforces its own limits:
#   --ram-budget  caps every buffer and cache it allocates
#   --io-limit    throttles its own SSD reads (500M ~ SATA)
#   taskset       limits the cores it may use
taskset -c 0-3 ./qwen4 bench --ram-budget 8G
taskset -c 0-3 ./qwen4 bench --ram-budget 8G --io-limit 500M
```

Expert reads use direct I/O, so the host's page cache cannot quietly hold the model and flatter the numbers. Memory bandwidth cannot be throttled, and llama.cpp has no RAM budget flag, so comparisons at 8 and 16 GB must also run on real machines: your laptop for 16 GB, and an Intel N100 mini PC or other 8 GB machine for the minimum tier.

### Report format
One line per run appended to bench/results.csv: date, git commit, machine, CPU, RAM cap, disk, engine or llama.cpp, then each measurement above.

## Distribution and install

Users run one command. It installs the engine from GitHub Releases and the packed model from Hugging Face, then tunes itself. The model cannot go on GitHub: release files are limited to about 2 GB each, and the model is ~32 GB.

| Item | Where | Notes |
|---|---|---|
| qwen4-linux-x64 | GitHub Releases | Static or near-static binary, glibc 2.31+ |
| qwen4-windows-x64.exe | GitHub Releases | Code-signed later; unsigned v1 will trigger SmartScreen |
| install.sh, install.ps1 | Repo root and Releases | The one-line installers |
| Packed model folder | Hugging Face model repo | Files and manifest.json with SHA-256 for each; Apache 2.0 license and Qwen notice included |

What the installer does:
1. Checks the CPU for AVX2 + FMA, RAM of at least 8 GB, free disk of at least 40 GB, and whether the target drive is an SSD. Stops with a clear message if not.
2. Downloads the engine binary for the OS and verifies its checksum.
3. Downloads the model files with resume support and verifies each SHA-256. Interrupted downloads continue where they stopped.
4. Runs the self-tuner.
5. Prints the command to start chatting.

```
# Linux
curl -fsSL https://raw.githubusercontent.com/<you>/qwen4-laptop/main/install.sh | bash
# Windows (PowerShell)
irm https://raw.githubusercontent.com/<you>/qwen4-laptop/main/install.ps1 | iex
```

### Licensing
- Qwen4-35B-A3B is Apache 2.0, so redistributing repacked weights is allowed with the license and notice kept.
- If the repack starts from a third-party GGUF (for example Unsloth's), check that repo's license too.
- Pick a permissive license for the engine (MIT or Apache 2.0).

## Repository layout

```
qwen4-laptop/
├── README.md
├── LICENSE
├── Makefile                 # also CMakeLists.txt for the Windows build
├── install.sh / install.ps1
├── src/
│   ├── main.c               # CLI; built for plain x86-64, checks CPU first
│   ├── model.c / model.h    # forward pass, layer order, MTP
│   ├── deltanet.c           # Gated DeltaNet layers + state banks
│   ├── attention.c          # Qwen Sparse Attention + KV cache
│   ├── moe.c                # router, expert FFN
│   ├── experts.c            # expert cache, prefetch, I/O queue
│   ├── ngram.c              # hashing, row fetch, page cache
│   ├── tokenizer.c          # BPE + chat template
│   ├── sampler.c
│   ├── tuner.c
│   ├── loader.c             # manifest, mmap, file handles
│   ├── cpu.c                # CPUID, dispatch table
│   ├── kernels_scalar.c
│   ├── kernels_avx2.c       # -march=x86-64-v3
│   ├── kernels_avxvnni.c    # -mavxvnni, used only if detected
│   ├── platform.h
│   ├── platform_linux.c
│   └── platform_win.c
├── tools/
│   ├── repack.py            # GGUF -> packed folder
│   ├── dump_reference.sh    # runs llama-eval-callback on the test prompts
│   └── compare.py           # engine dumps vs reference dumps
├── tests/
│   ├── prompts/             # the 20 test prompts
│   ├── golden_small/        # 2-layer reference dumps for CI
│   └── test_kernels.c
├── bench/
│   ├── bench.sh
│   └── results.csv
└── .github/workflows/ci.yml
```

## Build milestones

Every milestone has to pass its exit check before the next one builds on it.

1. **M0 — Facts and reference.** Read Qwen4's config.json and llama.cpp's Qwen4 code; correct the model-facts table. Write the 20 test prompts. Run tools/dump_reference.sh to save llama.cpp's layer outputs.
   Exit: facts table confirmed; dumps saved for all 20 prompts; baseline rows in results.csv.
2. **M1 — Repacker and loader.** tools/repack.py writes the packed folder; loader.c reads the manifest, memory-maps the backbone and opens expert and n-gram files.
   Exit: every tensor read back through the loader matches the GGUF byte for byte.
3. **M2 — Tokenizer and single layers.** Tokenizer and chat template; scalar C versions of one DeltaNet layer, one sparse-attention layer, the router and one expert, and the n-gram lookup.
   Exit: token IDs match llama.cpp on all prompts; each layer type matches its reference dump.
4. **M3 — Full forward pass, everything in RAM.** All 40 layers with no RAM budget. AVX2 matrix-vector kernels with scalar twins.
   Exit: `make check-full` passes (criteria above).
5. **M4 — Experts streamed from SSD.** Packed expert blobs, direct reads through the pread thread pool, simple fixed cache.
   Exit: `make check-full` passes with --ram-budget 16G, then 8G.
6. **M5 — N-gram table from SSD.** Row reads and the page cache.
   Exit: same output; n-gram cost under ~2 ms per token.
7. **M6 — Smart cache and prefetch.** Frequency-based cache with pinning; next-layer router prefetch; compute and I/O overlap.
   Exit: hit rate and tok/s logged at 8 and 16 GB budgets; generation faster than M4.
8. **M7 — MTP.** Two-token verify pass and DeltaNet state banks.
   Exit: output identical with MTP on and off; acceptance rate logged; generation faster than M6.
9. **M8 — Kernel and thread speed.** Tune AVX2 kernels, add the AVX-VNNI path, pin threads to performance cores, speed up prompt processing.
   Exit: faster than llama.cpp on your laptop at 16 GB and on an 8 GB machine.
10. **M9 — Tuner and Windows.** tuner.c, platform_win.c, Windows CI.
    Exit: tests pass on Windows; tuner picks sensible settings on 3 different machines.
11. **M10 — Release v1.** Installers, model upload to Hugging Face, README with measured speeds per tier, test on a real minimum-spec machine (Intel N100).
    Exit: a fresh machine goes from one command to a chat answer without manual steps.

## Risks and open questions

The biggest risk is that llama.cpp is already close to the hardware limit, so M0's baseline decides how much is worth building.

| Risk | Effect | Mitigation |
|---|---|---|
| Model details differ from public reports | Wrong layer math or file layout | M0 confirms everything against config.json and llama.cpp code before any engine code |
| llama.cpp is already near the bandwidth limit | Little speed gain on 16 GB+ machines | Focus wins on 8 GB machines and slow disks, where expert-aware caching matters most |
| Slow storage on cheap laptops (SATA, eMMC) | 1–2 tok/s or less | Tuner warns; v1.1 option of lower-bit experts to halve SSD reads |
| Windows I/O and antivirus scanning of large files | Slow or uneven reads | Test Windows reads early (in M4, not M9); document a Defender exclusion |
| Memory bandwidth cannot be simulated on the dev box | Wrong speed promises for the minimum tier | Test on a real Intel N100 machine before release |
| Laptop thermal throttling | Speeds drop after a minute | Report 5-minute sustained speed, not only bursts |
| Router or n-gram hash mismatch | Quietly wrong output | Bit-exact tests for hashing; router top-8 check on every prompt |

Open questions to settle in M0:
- Is there a shared expert in each MoE layer, and how big is it?
- Exact size of one expert blob at the chosen quantization.
- How much KV cache the sparse-attention layers need at 32K context.
- Whether the n-gram table sits on one layer or several.
- Which GGUF quantization to repack from, and that repo's license.
