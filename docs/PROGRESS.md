# Progress and lessons

Newest first within each section. Dates are 2026.

## Status (9 Dec)

| Milestone | State | Evidence |
|---|---|---|
| M0 facts and reference | done | docs/FACTS.md; ~/ref has dumps for all 20 prompts (llama.cpp 279ba5e, UD-Q4_K_M) |
| M1 repacker and loader | done | `build/test_loader ~/packed`: every tensor read through the loader's offsets matches the GGUF SHA-256 |
| M2 tokenizer and single layers | done | token ids identical on all 20 prompts; every block of all 40 layers matches llama.cpp on llama.cpp's own inputs (cosine >= 0.99999, router sets 100%) |
| M3 full forward pass | working, see criteria below | `tools/check_full.sh` |
| M4-M10 | not started | |

Baseline rows for llama.cpp are not in bench/results.csv yet.

## Lessons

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
