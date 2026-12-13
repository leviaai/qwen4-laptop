// Qwen4-35B-A3B model: hyperparameters, weights, inference state, forward pass.
// The math is documented in docs/FACTS.md ("Exact forward pass").
#ifndef QW_MODEL_H
#define QW_MODEL_H

#include "common.h"
#include "json.h"

#define QW_MAX_LAYERS 48
#define QW_MAX_BATCH 512   // tokens per forward call (prefill batches; experts are read once per batch)
// forward calls of at least this many tokens take the prefill path when experts stream from the SSD:
// misses go through the bypass ring and never enter the cache. Decoding (MTP verify) must stay below it.
#define QW_STREAM_MIN_T 8
#define QW_MAX_PLE_HEADS 16

// A weight matrix as llama.cpp stores it: rows of `cols` elements, one row per output.
typedef struct {
    int type;
    int rows, cols;
    size_t row_bytes;
    const uint8_t *data;
} qw_mat;

typedef struct {
    int n_embd, hc, hc_lr, n_layer, n_layer_all, n_vocab;
    float eps;
    // DeltaNet
    int ssm_conv, ssm_state, ssm_groups, ssm_vheads, ssm_inner;
    // attention
    int n_head, n_head_kv, head_dim, n_rot;
    float rope_base;
    int idx_heads, idx_dim, idx_top_k, kpool;
    // MoE
    int n_expert, n_expert_used, n_ff_exp, n_ff_shexp;
    // PLE n-gram
    int ple_layer, ple_ngram, ple_heads_per_ngram, ple_heads, ple_dim, ple_conv, ple_eos;
    uint64_t ple_mult[4];
    uint32_t ple_offset[QW_MAX_PLE_HEADS], ple_vocab[QW_MAX_PLE_HEADS];
    int recurrent[QW_MAX_LAYERS];
    int eos_token;
} qw_hparams;

typedef struct {
    int type;
    int rows, cols;
    size_t row_bytes, offset, size;
} qw_expert_part;

typedef struct {
    // hyper-connection mixers
    const float *hc_attn_norm, *hc_ffn_norm;
    qw_mat hc_attn_down, hc_attn_up, hc_ffn_down, hc_ffn_up;
    // DeltaNet
    qw_mat qkv_gate, beta_alpha, ssm_out;
    const float *conv1d, *dt_bias, *ssm_a, *ssm_norm;
    // QSA attention
    qw_mat wq, wk, wv, wo, idx_q, idx_k;
    const float *q_norm, *k_norm, *idx_q_norm, *idx_k_norm;
    // PLE (layer 1 only)
    qw_mat ple_key, ple_value;
    const float *ple_norm_key, *ple_norm_query, *ple_norm_conv;
    const qw_f16 *ple_conv1d;
    // MoE
    qw_mat router, sh_gate, sh_up, sh_down;
    const float *sh_gate_inp;
    qw_expert_part ex_gate, ex_up, ex_down;
    int64_t ex_offset;          // first blob of this layer in experts.bin
    size_t ex_blob;             // bytes per expert blob
    // MTP (layer n_layer only)
    qw_mat eh_proj, mtp_head_down, mtp_head_up;
    const float *mtp_enorm, *mtp_hnorm, *mtp_head_norm;
} qw_layer;

struct qw_experts;
struct qw_ngram;

typedef struct {
    qw_hparams hp;
    json *manifest;
    char dir[1024];
    const uint8_t *backbone;
    size_t backbone_size;
    int backbone_anon;          // read into huge-page memory (default) rather than file-mapped
    const uint8_t *backbone_file;   // with backbone_anon: a file mapping for the sparsely read token embeddings
    size_t backbone_sparse;     // bytes of backbone_size that were given back (read through backbone_file)
    qw_mat tok_embd, output, out_hc_down, out_hc_up;
    qw_mat output_draft;   // optional IQ4_NL copy of output for the MTP draft (data NULL: use output)
    const float *out_hc_norm;
    qw_layer layers[QW_MAX_LAYERS];
    struct qw_experts *experts;
    struct qw_ngram *ngram;
} qw_model;

// Load manifest + backbone; experts and n-gram sources are opened by experts.c / ngram.c.
// Returns 0 on success, or prints the reason and returns -1.
int  qw_model_load(qw_model *m, const char *dir);
void qw_model_free(qw_model *m);
// find a tensor in the manifest; returns NULL if absent
const json *qw_model_tensor(const qw_model *m, const char *name);

// ---------------------------------------------------------------- inference

typedef struct {
    int max_ctx;      // KV capacity in tokens
    int max_batch;    // tokens per forward call
    int n_threads;
    int spec;         // > 0: speculative decoding (MTP): second DeltaNet bank, MTP layer KV, records
} qw_ctx_params;

typedef struct qw_ctx qw_ctx;

qw_ctx *qw_ctx_new(qw_model *m, qw_ctx_params p);
void    qw_ctx_free(qw_ctx *c);
void    qw_ctx_reset(qw_ctx *c);
int     qw_ctx_pos(const qw_ctx *c);
// Run n tokens (n <= max_batch) at the current position. If logits != NULL it receives
// n_vocab floats per token for the tokens flagged in want (or only the last token if want == NULL).
// Returns 0 on success.
int qw_forward(qw_ctx *c, const int32_t *tokens, int n, float *logits, const uint8_t *want);

// ---- speculative decoding with the MTP head
// final residual (hc*n_embd floats) of each token of the last qw_forward call
const float *qw_ctx_hidden(const qw_ctx *c);
// Open a checkpoint before one qw_forward of at most 8 tokens; qw_ctx_commit(n_keep) then keeps the
// first n_keep of them (state and position) exactly as if only those had been run.
void qw_ctx_checkpoint(qw_ctx *c);
void qw_ctx_commit(qw_ctx *c, int n_keep);
// MTP block at positions pos0..: pairs h[t] (trunk residual at pos0+t) with tokens[t] (the token after it).
// logits: next-next token for flagged rows (last if want is NULL); h_out: residual for the next draft step.
int qw_mtp_forward(qw_ctx *c, const float *h, const int32_t *tokens, int n, int pos0, float *logits,
                   const uint8_t *want, float *h_out);

// debug taps: when set, the forward pass calls this with named intermediate tensors
typedef void (*qw_tap_fn)(void *ud, const char *name, int layer, const float *data, int n_per_token, int n_tokens);
void qw_ctx_set_tap(qw_ctx *c, qw_tap_fn fn, void *ud);
// start reading the next layer's likely experts early (useful only when experts stream from the SSD)
void qw_ctx_set_prefetch(qw_ctx *c, int on);
// MoE routing tap: top-k expert ids per token
typedef void (*qw_route_fn)(void *ud, int layer, const int32_t *ids, const float *w, int k, int n_tokens);
void qw_ctx_set_route_tap(qw_ctx *c, qw_route_fn fn, void *ud);
// Debug: run one block (kind 0 attention/DeltaNet, 1 MoE) of layer il on inputs x [T][n_embd].
int qw_debug_block(qw_ctx *c, int il, int kind, int T, const float *x, float *o);
int qw_debug_hc(qw_ctx *c, int il, int T, const float *R_in, const float *attn_o, const float *ffn_o,
                float *x1, float *x2, float *R_out);

// stats
typedef struct {
    double t_matmul, t_attn, t_deltanet, t_moe, t_experts_wait, t_ngram, t_other;
    uint64_t tokens;
} qw_stats;
qw_stats *qw_ctx_stats(qw_ctx *c);
// section profile of all forward calls since the last reset (wall time)
void qw_prof_print(FILE *f, int tokens);
void qw_prof_reset(void);

// matrix x batch helper used by the layers: Y[t][r] = W[r] . X[t]
void qw_matmul(const qw_mat *W, const float *X, int T, int ldx, float *Y, int ldy, void *scratch);
// up to QW_MM_MULTI matrices with the same number of columns on the same X, in one pool dispatch; each
// Y[i] is bit-identical to qw_matmul(W[i], ...)
#define QW_MM_MULTI 5
void qw_matmul_multi(int n, const qw_mat *const *W, const float *X, int T, int ldx, float *const *Y, const int *ldy, void *scratch);
// one DeltaNet state update for one head (S x S state; Msrc may equal M); out may be NULL
void qw_dn_step(int S, const float *Msrc, float *M, const float *q, const float *k, const float *v,
                float beta, float decay, float *out);

#endif
