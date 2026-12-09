# Qwen4-35B-A3B: confirmed facts (M0)

Sources, checked 9 Dec 2026:
- GGUF metadata of `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M (repo sha 3260a77d), dumped with `tools/gguflib.py`.
- llama.cpp commit 279ba5e (9 Dec 2026, newer than b12969): `src/models/qwen4exp.cpp`,
  `src/models/delta-net-base.cpp`, `ggml/src/ggml-cpu/ops.cpp` (gated delta net, IMRoPE),
  `src/llama-graph.cpp` (build_moe_ffn).
- The model card in the Unsloth repo.

llama.cpp calls the architecture `qwen4exp`. Where this file disagrees with SPEC.md, this file wins.

## Corrections to the spec's facts table

| Spec said | Confirmed |
|---|---|
| 40 layers: 10 × (3 DeltaNet + 1 sparse attention) | Yes. Layer i is sparse attention (QSA) when (i+1) % 4 == 0: layers 3, 7, …, 39. Block 40 is the MTP layer. |
| 256 experts, 8 active | Yes, **plus 1 shared expert** per layer (FFN 512, own sigmoid gate). |
| N-gram table, 16 rows per token | Yes: "PLE" n-gram table on **one layer only (layer index 1, the second layer)**. 16 heads = 2 n-gram orders (bigram, trigram) × 8 heads. Rows are 128 wide. |
| Built-in MTP head | Yes, block 40. It is a full QSA + MoE layer **with its own 256 experts** (~0.55 GB, Q5_K). |
| Dense backbone ~2.2 GB | **~2.9 GB** in UD-Q4_K_M: 2.0 GB per-layer weights + 0.54 GB output head (Q8_0) + 0.35 GB token embeddings (Q5_K). |
| Routed experts ~17 GB | **20.7 GB** (20.15 GB trunk + 0.55 GB MTP). |
| N-gram table ~12 GB, rows ~80 bytes | 11.52 GB, IQ4_NL, **72 bytes per row**, 160,003,584 rows. It is the whole of split file 2. |
| Not mentioned | **Hyper-connections**: the residual is 4 parallel streams (4 × 2048 = 8192 floats), mixed by low-rank (256) gated mixers before every block. There is no plain RMSNorm/residual. |
| Not mentioned | The sparse attention has a **lightning-style indexer** (4 heads × 128) that scores blocks of 4 tokens and keeps the top 512 blocks (2048 tokens) plus the incomplete tail block. Below ~2048 tokens of context it is exactly dense causal attention. |

## Dimensions (from GGUF metadata)

| Item | Value |
|---|---|
| hidden size (n_embd) | 2048 |
| hyper-connection streams (hc) | 4 (residual width 8192), mixer low rank 256 |
| vocab | 248,320; tokenizer `gpt2` BPE, pre-tokenizer `qwen4`, no BOS added |
| EOS | 248046 (`<|im_end|>`); pad / PLE EOS = 248044 |
| RMS norm eps | 1e-6 |
| DeltaNet (30 layers) | 16 QK heads × 128, 32 V heads × 128, conv kernel 4 over 8192 channels (q 2048, k 2048, v 4096) |
| QSA attention (10 layers) | 16 Q heads × 256 (query and gate interleaved per head), 2 KV heads × 256, q/k RMSNorm per head |
| RoPE | 64 of 256 dims, NEOX pairing (i, i+32), base 1e7. IMRoPE sections [11,11,10,0]; with text positions it reduces to plain NEOX RoPE. |
| indexer | 4 heads × 128, one shared key head, block size (compress ratio) 4, budget 2048 tokens |
| MoE | 256 experts, top-8, softmax over all 256 then top-8 renormalised to sum 1 (no extra scale); expert FFN 512 SwiGLU |
| shared expert | FFN 512 SwiGLU, scaled by sigmoid(w · x) |
| PLE n-gram | layer 1, n-gram size 3, 8 heads per order, head dim 128, conv kernel 4 with dilation 3 over 8192 channels |
| context | 1,048,576 native (v1 caps at 32K) |

## Quantization types in UD-Q4_K_M

| Tensors | Type |
|---|---|
| expert gate/up, layers 0–7 | IQ4_XS |
| expert gate/up, layers 8–31 | Q4_K |
| expert gate/up, layers 32–39 / MTP | Q5_K |
| expert down, layers 0–31 / 32–39 / MTP | Q5_K / Q6_K / Q5_K |
| most backbone matrices | Q8_0 |
| token_embd | Q5_K; output head: Q8_0 |
| indexer q/k proj, ple_key, ple_value | BF16 |
| router (ffn_gate_inp), norms, ssm_a, dt bias, conv1d | F32; ple_conv1d F16 |
| n-gram table | IQ4_NL |
| MTP layer matrices | Q5_K |

Kernels needed: dot products for Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, BF16, F32; row dequant for Q5_K (embedding) and IQ4_NL (n-gram rows).

## Expert blob sizes (gate + up + down of one expert)

| Layers | Types | Blob |
|---|---|---|
| 0–7 | IQ4_XS / IQ4_XS / Q5_K | 1,835,008 B (448 × 4 KB) |
| 8–31 | Q4_K / Q4_K / Q5_K | 1,900,544 B (464 × 4 KB) |
| 32–39 | Q5_K / Q5_K / Q6_K | 2,301,952 B (562 × 4 KB) |
| 40 (MTP) | Q5_K × 3 | 2,162,688 B (528 × 4 KB) |

Every blob is already a multiple of 4 KB. Blob sizes differ between layer groups, so experts.bin keeps a per-layer base offset plus `expert × blob_size`.
Per token: 320 trunk experts ≈ 0.61 GB.

## Per-token state at 32K context

| Item | Size |
|---|---|
| DeltaNet state: 30 layers × 32 heads × 128 × 128 fp32 | 62.9 MB (two banks for MTP: 126 MB) |
| DeltaNet conv state: 30 × 3 × 8192 fp32 | 2.9 MB |
| PLE conv history: 9 × 8192 fp32 | 0.3 MB |
| KV cache: 10 layers × 2 heads × 256 × (K+V) fp16 | 20 KB/token, 640 MB at 32K |
| Indexer key cache: 10 layers × (raw 128 + pooled 128) | 5 KB/token in fp16, 160 MB at 32K |

## Exact forward pass (one token, as llama.cpp computes it)

Notation: `rms(x)` = x / sqrt(mean(x²) + eps). A "grouped" norm normalises each 2048-wide stream separately and
multiplies by an [8192] gamma (the converter already folded gammas to 1 + w).

1. `e = token_embd[tok]` (2048). Residual R = 4 copies of e (4 × 2048).
2. PLE (layer 1 only, before its mixer):
   - Context `c0 = tok`, `c1, c2` = previous tokens. Walking back, a missing token or PLE-EOS (248044) cuts the
     window: it and everything older become 248044. The token's own EOS does not cut.
   - For n = 2, 3: `mixed = XOR_{j<n} (uint64)c_j * mult[j]` (wrapping uint64). For g in 0..7: head h = (n-2)*8+g,
     `row = mixed % vocab[h] + offset[h]`. Gather 16 rows × 128 → emb (2048).
   - `key = ple_key · emb` (8192), `value = ple_value · emb` (2048).
   - `k = grouped_rms(key) * norm_key`, `q = grouped_rms(R) * norm_query`;
     per stream s: `d_s = dot(k_s, q_s) / sqrt(2048)`, `gate_s = sigmoid(sign(d_s) * sqrt(max(|d_s|, 1e-6)))`.
   - `gated_s = value * gate_s` (4 × 2048).
   - `n = grouped_rms(gated) * norm_conv` (8192). Causal depthwise conv, kernel 4, dilation 3:
     `y[c,t] = Σ_k w[k,c] · n[c, t − (3−k)·3]` with history of earlier tokens (9 past columns kept).
   - `R = R + gated + silu(y)`.
3. Each of layers 0..39:
   - **Mixer** (`hc_mix`): `xn = grouped_rms(R) * hc_norm` (8192). `[lo | inject] = (W_down_inject · xn) / 4`
     (256 + 4). `gate = W_up · silu(lo)` (8192). `x = mean over 4 streams of (xn_s * sigmoid(gate_s))` (2048).
   - Token mixer on x: DeltaNet or QSA (below) → o (2048).
   - **Combine**: `R_s += 2·sigmoid(inject_s) · o` for each stream s.
   - Mixer again with the hc_ffn weights → x; MoE(x) → o; combine with that mixer's inject.
4. Head: mixer with output_hc_* weights (no inject) → x (2048). Logits = `output · x`.
5. MTP input `h` is the final R (8192) before the head mixer.

**DeltaNet layer** (x 2048):
- `qkvz = W_qkv_gate · x` → qkv (8192) + z (4096). `[beta | alpha] = W_beta_alpha · x` (32 + 32).
- Conv: per channel, `y = Σ_{k=0..3} w[k] · col[t−3+k]` over the last 3 inputs + current, then silu.
- q = y[0:2048], k = y[2048:4096] (16 heads × 128), v = y[4096:8192] (32 heads × 128).
- `q, k` L2-normalised per head: `x / sqrt(sum(x²) + eps)`, computed as rms_norm(eps/128)/sqrt(128).
- `beta = sigmoid(beta)`, `g = softplus(alpha + dt_bias) * ssm_a` (ssm_a already = −exp(A_log)).
- V head h (0..31) uses q/k head **h % 16**. State S_h is 128×128 fp32:
  `S *= exp(g)`; `δ = (v − Sᵀk)·beta`; `S += k δᵀ`; `out = (Sᵀq) / sqrt(128)`.
- `out = rms(out_h) * ssm_norm * sigmoid(z_h)` per head (sigmoid, not silu as in Qwen3.5). `o = ssm_out · out`.

**QSA layer** (x 2048):
- `qg = W_q · x` (8192): per head h, q = qg[h*512 : h*512+256], gate = qg[h*512+256 : h*512+512].
- `k = W_k · x`, `v = W_v · x` (2 heads × 256). RMSNorm q and k per head (q_norm, k_norm). RoPE on dims 0..63.
- GQA: Q heads 0–7 use KV head 0, 8–15 use KV head 1. Scale 1/16. Softmax over the selected cells.
- `o = W_o · (attn * sigmoid(gate))`.
- Selection (only matters past 2048 tokens): indexer keys `kr = W_ik · x` (128, cached raw); every complete block
  of 4 cells gets a pooled key `rope(rms(mean(kr)) * k_norm)` at the block's first position. Query
  `iq = rope(rms(W_iq · x) * q_norm)` (4 heads × 128). Block score = Σ_heads relu(iq_h · pk) / sqrt(128). Keep the
  top 512 visible blocks plus the incomplete tail block, mask the rest.

**MoE** (x 2048):
- `p = softmax(W_router · x)` (256, fp32 router weights). Top-8 by p; weights = p_top / sum(p_top).
- Expert e: `down_e · (silu(gate_e · x) * (up_e · x))`. Sum weighted.
- Shared: `sigmoid(w_sh · x) * down_sh · (silu(gate_sh · x) * (up_sh · x))`. Output = routed + shared.

## Answers to the spec's open questions
- Shared expert: yes, one per layer, FFN 512, ~3.3 MB/layer in Q8_0. It stays in RAM with the backbone.
- Expert blob size: 1.75–2.2 MB (table above).
- KV cache at 32K: ~640 MB fp16, plus ~160 MB for indexer keys.
- N-gram table: one layer (index 1).
- GGUF: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M, Apache 2.0 (repo card says `license: apache-2.0`).

## Things the engine must reproduce exactly (from reading the code)
- V head → K head mapping is `h % 16`, not `h / 2`.
- MoE weights are renormalised over the top 8; the sum is clamped to ≥ 6.1e-5.
- The mixer's `1/hc` scale applies to both the low-rank input and the inject values.
- The combine weight is `2·sigmoid(inject)`, not `sigmoid`.
- PLE hash uses wrapping uint64 multiply; the window resets at PLE-EOS (248044), not at `<|im_end|>`.
- llama.cpp quantizes matmul activations (Q8_K for K-quants, Q8_0 for Q8_0 and IQ4_NL), so the engine should do
  the same to match bit-for-bit where possible.
