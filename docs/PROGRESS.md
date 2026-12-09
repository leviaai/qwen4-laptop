# Progress and lessons

Newest first within each section. Dates are 2026.

## Status (9 Dec, evening)

| Milestone | State | Evidence |
|---|---|---|
| M0 facts and reference | done | docs/FACTS.md; ~/ref has dumps for all 20 prompts (llama.cpp 279ba5e, UD-Q4_K_M) |
| M1 repacker and loader | done | `make check-loader`: every tensor read through the loader's offsets matches the GGUF SHA-256 (PASS, 346 s) |
| M2 tokenizer and single layers | done | token ids identical on all 20 prompts; every block of all 40 layers matches llama.cpp on its own inputs (cosine >= 0.99999, router sets 100%) |
| M3 full forward pass | done except KLD, see below | check-full: teacher and perplexity PASS, KLD FAIL (about 1.4x the floor) |
| M4 experts from SSD | done | check-full with --ram-budget 16G and 8G gives results identical to in-RAM on every number (6,388/6,601 teacher, KLD 0.026882, PPL 6.4236): streaming changes nothing. Same KLD FAIL as M3 |
| M5 n-gram from SSD | done | 0.9 ms/token at 8G (target < 2 ms) |
| M6 smart cache and prefetch | partly | frequency cache with ageing and pinning, and experts computed in waves as they arrive: done. Next-layer router prefetch: done, but slower on this NVMe, so off by default (`--prefetch`) |
| v0.9 Linux release | packaged | static binary (`make release`), install.sh, `qwen4 doctor`, README |
| M7-M10 | not started | |

### check-full (whole model in RAM, 9 Dec)

| check | engine | llama.cpp floor (--no-repack) | rule | result |
|---|---|---|---|---|
| teacher agreement, 6,601 tokens / 22 prompts | 96.77% | 97.12% | >= floor - 1 pt | PASS |
| mean KLD, wikitext-2, 40 x 512 | 0.026882 | 0.019456 | <= 1.10 x floor | FAIL (1.38x) |
| 99% KLD | 0.289203 | 0.211098 | <= 1.10 x floor | FAIL (1.37x) |
| same top token | 93.49% | 94.44% | >= floor - 0.5 pt | FAIL (-0.95 pt) |
| perplexity | 6.4236 | 6.4041 (llama.cpp) | within 0.5% | PASS (+0.30%) |

The noise floor depends on llama.cpp's own code path. On the same 8 quick chunks:

| run | mean KLD | 99% KLD | same top |
|---|---|---|---|
| llama.cpp --no-repack, batch 512 (the floor) | 0.017897 | 0.200194 | 94.51% |
| llama.cpp default weights, batch 64 | 0.023894 | 0.246677 | 93.73% |
| engine | 0.028881 | 0.289054 | 93.73% |

Changing only llama.cpp's batch size uses up most of the 10% KLD allowance. The engine is still
about 1.2x the batch-64 run. Suspects, not yet tested:
- QSA attention: llama.cpp uses flash attention with fp16 K/V and online softmax.
- The order of the expert weighted sum.
- Q8_K quantization of the activations at batch > 1.

### Speed (bench/results.csv, AMD EPYC 7282, 16 threads, 512-token prompt + 256 greedy tokens)

| setup | prompt tok/s | gen tok/s | hit | SSD MB/tok | peak RSS |
|---|---|---|---|---|---|
| llama.cpp (llama-bench) | 57.25 | 10.27 | | | |
| engine, in RAM | 30.68 | 11.27 | | | 19.5 GB |
| engine, --ram-budget 8G | 27.55 | 8.66 | 70.6% | 187 | 7.85 GB |
| same, prefetch on | 27.42 | 8.35 | 70.7% | 187 | |
| 8G, --io-limit 2G | 14.91 | 6.17 | | | |
| 8G, --io-limit 1G | 8.52 | 4.32 | | | |

Profile at 12 tok/s, whole model in RAM, 16 threads, 95% busy. Times are ms per token:

| part | ms/token | share | notes |
|---|---|---|---|
| DeltaNet | 27.1 | 33% | in-proj 15.6 |
| MoE | 21.8 | 27% | |
| hyper-connection mixer | 13.5 | 16% | |
| output head | 10.1 | 12% | |
| QSA | 8.0 | 10% | |

Generation is bound by memory bandwidth: about 3.4 GB per token at about 42 GB/s.

## Lessons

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
