// Forward pass of Qwen4-35B-A3B. Follows llama.cpp's qwen4exp graph; see docs/FACTS.md.
// Activations are fp32; matmul inputs are quantized to each weight type's vec_dot format as
// llama.cpp does. Every buffer is allocated in qw_ctx_new: nothing is allocated while generating.
#include <math.h>
#include "model.h"
#include "experts.h"
#include "kernels.h"
#include "ngram.h"
#include "platform.h"

#define SQR(x) ((x) * (x))

typedef struct {
    // DeltaNet layer state
    float *conv;      // [conv-1][conv_channels], oldest first
    float *S;         // [vheads][state][state], stored transposed as llama.cpp: M[j][i] = S[i][j]
    float *S2;        // second fp32 bank (speculative decoding): a checkpointed verify writes here
    float *conv_bak;  // conv state at the checkpoint
} dn_state;

// What a checkpointed forward records so an accepted prefix can be replayed after a rejection
#define QW_REC_T 8
typedef struct {
    float *qkv;       // [layer][QW_REC_T][conv_ch] normalized q, k and v
    float *raw;       // [layer][QW_REC_T][conv_ch] conv inputs
    float *bg;        // [layer][QW_REC_T][2*vheads] beta, decay
    float *ple_nrm;   // [QW_REC_T][hc*E] PLE history entries
    float *ple_bak;   // PLE history at the checkpoint
} qw_rec;

typedef struct {
    qw_f16 *K, *V;    // [ctx][kv_heads][head_dim]
    qw_f16 *kraw;     // [ctx][idx_dim] indexer raw keys
    qw_f16 *kpool;    // [ctx/kpool][idx_dim] pooled, normed, roped block keys
} attn_state;

struct qw_ctx {
    qw_model *m;
    qw_ctx_params p;
    int pos;
    int32_t *tokens;              // [max_ctx] every token so far (n-gram hash context)
    dn_state dn[QW_MAX_LAYERS];
    attn_state at[QW_MAX_LAYERS];
    float *ple_hist;              // [(conv-1)*ngram][hc*E] normalized PLE values of past tokens, oldest first

    // per-batch work buffers (B = max_batch)
    float *R;                     // [B][hc*E] residual streams
    float *x;                     // [B][E]
    float *o;                     // [B][E]
    float *xn;                    // [B][hc*E]
    float *g;                     // [B][hc*E]
    float *lo;                    // [B][hc_lr + hc]
    float *big;                   // [B][max(12288, 8192+...)]
    float *big2;                  // [B][8192]
    float *small;                 // [B][512]
    float *attn_out;              // [B][n_head*head_dim]
    float *scores;                // [threads][max_ctx]
    float *idx_scores;            // [max_ctx/kpool]
    int32_t *sel;                 // [B][sel_stride] selected cells per token (sparse attention)
    int sel_stride;
    uint8_t *qscratch;            // quantized activations [B][max row bytes]
    float *logits_tmp;            // [n_vocab]
    float *moe_h;                 // [B*n_used][n_ff]
    float *moe_g;                 // [B*n_used][n_ff]
    float *moe_out;               // [B*n_used][E]
    uint8_t *moe_q;               // quantized expert activations
    int32_t *moe_ids;             // [B][n_used]
    float *moe_w;                 // [B][n_used]
    float *ple_emb;               // [B][E]
    uint32_t *ple_rows;           // [B][ple_heads]

    qw_tap_fn tap;
    void *tap_ud;
    qw_route_fn route_tap;
    void *route_ud;
    qw_stats st;
    // speculative decoding (MTP)
    float *hout;                  // [B][hc*E] final residual of each token of the last forward (MTP input)
    float *mtp_in;                // [B*hc][2E] MTP eh_proj input
    qw_rec rec;
    int ckpt, ckpt_pos, ckpt_T;   // a checkpoint is open; position and tokens of the checkpointed forward
    int prefetch;                 // predict and start reading the next layer's experts
    struct moe_job *moe;          // MoE work area (grouping and waves), one per context
};

static size_t moe_job_bytes(void);

static size_t max_qrow;   // bytes of the largest quantized activation row
static size_t qscratch_bytes;   // bytes of the context's qscratch (qw_matmul_multi checks its use)

// ---------------------------------------------------------------- small math helpers

static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
// y[i] *= sigmoid(g[i]) with the vector sigmoid (chunks of 256: whole groups of 8, as the kernel expects)
static inline void mul_sigmoid(int n, float *y, const float *g) {
    float s[256];
    for (int i0 = 0; i0 < n; i0 += 256) {
        const int m = QW_MIN(256, n - i0);
        qw_k.sigmoid(m, s, g + i0);
        for (int i = 0; i < m; i++) y[i0 + i] *= s[i];
    }
}
static inline float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

// y = x / sqrt(mean(x^2) + eps) * w  (w may be NULL)
static void rms_norm(const float *x, const float *w, float *y, int n, float eps) {
    double ss = 0;   // ggml accumulates the sum of squares in double (ggml_float)
    for (int i = 0; i < n; i++) ss += (double) x[i] * x[i];
    const float scale = 1.0f / sqrtf((float) (ss / n) + eps);
    if (w) for (int i = 0; i < n; i++) y[i] = (x[i] * scale) * w[i];
    else for (int i = 0; i < n; i++) y[i] = x[i] * scale;
}

// NEOX rotary embedding on the first n_rot dims of a head, exactly as ggml computes theta
static void rope(float *v, int n_rot, int pos, float base) {
    const float theta_scale = powf(base, -2.0f / (float) n_rot);
    float theta = (float) pos;
    const int half = n_rot / 2;
    for (int i = 0; i < half; i++) {
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

// ---------------------------------------------------------------- profiling (qwen4 -v)
// Wall time per section, accumulated over the whole run. Sections nest (moe contains moe.*).
enum { P_PLE, P_HCMIX, P_HC_NORM, P_HC_DOWN, P_HC_UP, P_HC_GATE, P_HCCOMB, P_DN, P_DN_IN, P_DN_CONV, P_DN_CORE, P_DN_OUT, P_QSA, P_MOE, P_MOE_ROUTE, P_MOE_SHEXP,
       P_MOE_GU, P_MOE_ACT, P_MOE_DOWN, P_MOE_SUM, P_HEAD, P_QUANT, P_NPROF };
static const char *prof_name[P_NPROF] = { "ple (n-gram)", "hc mixer", "  hc norms", "  hc down", "  hc up", "  hc gate", "hc combine", "deltanet", "  dn in-proj", "  dn conv+norm",
    "  dn recurrence", "  dn gate+out-proj", "sparse attention", "moe", "  router", "  shared expert", "  experts gate/up",
    "  swiglu+quant", "  experts down", "  weighted sum", "head (logits)", "act quantize (all matmuls)" };
static double prof_t[P_NPROF];
#define PROF(i, stmt) do { const double _t0 = qw_time(); stmt; prof_t[i] += qw_time() - _t0; } while (0)

// elementwise work over tokens: on the pool for batches, inline for 1-3 tokens (a dispatch costs more)
static void run_tasks(qw_task_fn fn, void *ctx, int n, int T) {
    if (T >= 4) qw_pool_run(fn, ctx, n);
    else for (int i = 0; i < n; i++) fn(ctx, i, 0);
}

void qw_prof_print(FILE *f, int tokens) {
    double total = 0;
    for (int i = 0; i < P_NPROF; i++) if (prof_name[i][0] != ' ' && i != P_QUANT) total += prof_t[i];
    fprintf(f, "profile (%d tokens, %.3f s):\n", tokens, total);
    for (int i = 0; i < P_NPROF; i++)
        fprintf(f, "  %-28s %8.2f ms/token  %5.1f%%\n", prof_name[i], 1000 * prof_t[i] / QW_MAX(tokens, 1), 100 * prof_t[i] / QW_MAX(total, 1e-9));
}
void qw_prof_reset(void) { memset(prof_t, 0, sizeof prof_t); }

// ---------------------------------------------------------------- matmul

typedef struct {
    const qw_mat *W;
    const uint8_t *xq;
    size_t qrow;
    int T;
    float *Y;
    int ldy;
    int chunk;
} mm_job;

static void mm_task(void *ctx, int task, int thread) {
    const mm_job *j = ctx;
    const int r0 = task * j->chunk, r1 = QW_MIN(j->W->rows, r0 + j->chunk);
    const int n = j->W->cols, type = j->W->type;
    // tiles of RB rows x TB tokens keep both the weights and the activations in L2 for big batches;
    // up to 4 tokens per pass over a row (bit-identical to one dot per token)
    const int RB = 32, TB = 32;
    for (int rb = r0; rb < r1; rb += RB) {
        const int re = QW_MIN(r1, rb + RB);
        for (int tb = 0; tb < j->T; tb += TB) {
            const int te = QW_MIN(j->T, tb + TB);
            for (int r = rb; r < re; r++) {
                const uint8_t *w = j->W->data + (size_t) r * j->W->row_bytes;
                for (int t = tb; t < te; t += 4) {
                    const int nx = QW_MIN(4, te - t);
                    const void *xs[4];
                    float out[4];
                    for (int k = 0; k < nx; k++) xs[k] = j->xq + (size_t) (t + k) * j->qrow;
                    qw_dotn(type, n, w, xs, nx, out);
                    for (int k = 0; k < nx; k++) j->Y[(size_t) (t + k) * j->ldy + r] = out[k];
                }
            }
        }
    }
}

typedef struct { int vt; const float *X; int ldx; uint8_t *xq; size_t qrow; int n; } q_job;
static void q_task(void *ctx, int t, int thread) {
    const q_job *j = ctx;
    qw_quantize_act(j->vt, j->X + (size_t) t * j->ldx, j->xq + (size_t) t * j->qrow, j->n);
}

void qw_matmul(const qw_mat *W, const float *X, int T, int ldx, float *Y, int ldy, void *scratch) {
    const int vt = qw_vec_dot_type(W->type);
    const size_t qrow = qw_row_bytes(vt, W->cols);
    uint8_t *xq = scratch;
    q_job qj = { vt, X, ldx, xq, qrow, W->cols };
    PROF(P_QUANT, if (T > 4) qw_pool_run(q_task, &qj, T); else for (int t = 0; t < T; t++) q_task(&qj, t, 0));
    const int nth = qw_pool_size();
    int chunk = (W->rows + nth * 4 - 1) / (nth * 4);
    if (chunk < 4) chunk = 4;
    mm_job j = { W, xq, qrow, T, Y, ldy, chunk };
    qw_pool_run(mm_task, &j, (W->rows + chunk - 1) / chunk);
}

// Several matrices on the same input (Y_i[t][r] = W_i[r] . X[t]): X is quantized once per vector type and the
// row chunks of all matrices run in one pool dispatch, so one barrier instead of n. Every output value is
// computed by mm_task exactly as qw_matmul computes it (the chunks only decide which thread does a row).
typedef struct { mm_job j[QW_MM_MULTI]; int first[QW_MM_MULTI + 1]; } mm_multi_job;
static void mm_multi_task(void *ctx, int task, int thread) {
    const mm_multi_job *m = ctx;
    int i = 0;
    while (task >= m->first[i + 1]) i++;
    mm_task((void *) &m->j[i], task - m->first[i], thread);
}

void qw_matmul_multi(int n, const qw_mat *const *W, const float *X, int T, int ldx, float *const *Y, const int *ldy, void *scratch) {
    QW_ASSERT(n >= 1 && n <= QW_MM_MULTI);
    mm_multi_job m;
    int vts[QW_MM_MULTI], nvt = 0;
    uint8_t *xqs[QW_MM_MULTI];
    size_t off = 0;
    const int nth = qw_pool_size();
    m.first[0] = 0;
    for (int i = 0; i < n; i++) {
        QW_ASSERT(W[i]->cols == W[0]->cols);
        const int vt = qw_vec_dot_type(W[i]->type);
        const size_t qrow = qw_row_bytes(vt, W[i]->cols);
        int k = 0;
        while (k < nvt && vts[k] != vt) k++;
        if (k == nvt) {   // first matrix with this vector type: quantize X for it
            vts[nvt] = vt;
            xqs[nvt] = (uint8_t *) scratch + off;
            off += ((size_t) T * qrow + 63) & ~(size_t) 63;
            QW_ASSERT(!qscratch_bytes || off <= qscratch_bytes);
            q_job qj = { vt, X, ldx, xqs[nvt], qrow, W[i]->cols };
            PROF(P_QUANT, if (T > 4) qw_pool_run(q_task, &qj, T); else for (int t = 0; t < T; t++) q_task(&qj, t, 0));
            nvt++;
        }
        int chunk = (W[i]->rows + nth * 4 - 1) / (nth * 4);
        if (chunk < 4) chunk = 4;
        m.j[i] = (mm_job) { W[i], xqs[k], qrow, T, Y[i], ldy[i], chunk };
        m.first[i + 1] = m.first[i] + (W[i]->rows + chunk - 1) / chunk;
    }
    for (int i = n + 1; i <= QW_MM_MULTI; i++) m.first[i] = m.first[n];
    qw_pool_run(mm_multi_task, &m, m.first[n]);
}

#define MATMUL(W, X, T, ldx, Y, ldy) qw_matmul(&(W), X, T, ldx, Y, ldy, c->qscratch)
// MATMUL2/MATMUL5: matrices on the same input X in one dispatch (qw_matmul_multi)
#define MATMUL2(W0, Y0, ld0, W1, Y1, ld1, X, T, ldx) do { \
    const qw_mat *w_[2] = { &(W0), &(W1) }; float *y_[2] = { Y0, Y1 }; const int l_[2] = { ld0, ld1 }; \
    qw_matmul_multi(2, w_, X, T, ldx, y_, l_, c->qscratch); } while (0)

// ---------------------------------------------------------------- context

static void *zalloc_f(size_t n) { return qw_alloc(n * sizeof(float)); }

qw_ctx *qw_ctx_new(qw_model *m, qw_ctx_params p) {
    const qw_hparams *h = &m->hp;
    qw_ctx *c = qw_alloc(sizeof *c);
    c->m = m;
    c->p = p;
    const int B = p.max_batch, E = h->n_embd, H = h->hc * h->n_embd;
    const int conv_ch = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner;
    c->tokens = qw_alloc(sizeof(int32_t) * (size_t) p.max_ctx);
    for (int il = 0; il < h->n_layer_all; il++) {
        if (h->recurrent[il]) {
            c->dn[il].conv = zalloc_f((size_t) (h->ssm_conv - 1) * conv_ch);
            c->dn[il].S = zalloc_f((size_t) h->ssm_vheads * h->ssm_state * h->ssm_state);
            if (p.spec) {
                c->dn[il].S2 = zalloc_f((size_t) h->ssm_vheads * h->ssm_state * h->ssm_state);
                c->dn[il].conv_bak = zalloc_f((size_t) (h->ssm_conv - 1) * conv_ch);
            }
        } else if (il < h->n_layer || p.spec) {
            const size_t kv = (size_t) p.max_ctx * h->n_head_kv * h->head_dim;
            c->at[il].K = qw_alloc(kv * sizeof(qw_f16));
            c->at[il].V = qw_alloc(kv * sizeof(qw_f16));
            c->at[il].kraw = qw_alloc((size_t) p.max_ctx * h->idx_dim * sizeof(qw_f16));
            c->at[il].kpool = qw_alloc((size_t) (p.max_ctx / h->kpool + 1) * h->idx_dim * sizeof(qw_f16));
        }
    }
    c->ple_hist = zalloc_f((size_t) (h->ple_conv - 1) * h->ple_ngram * H);
    c->R = zalloc_f((size_t) B * H);
    c->x = zalloc_f((size_t) B * E);
    c->o = zalloc_f((size_t) B * E);
    c->xn = zalloc_f((size_t) B * H);
    c->g = zalloc_f((size_t) B * H);
    c->lo = zalloc_f((size_t) B * (h->hc_lr + h->hc));
    c->big = zalloc_f((size_t) B * (conv_ch + h->ssm_inner));
    c->big2 = zalloc_f((size_t) B * H);
    c->small = zalloc_f((size_t) B * 512);
    c->attn_out = zalloc_f((size_t) B * h->n_head * h->head_dim);
    c->scores = zalloc_f((size_t) qw_pool_size() * p.max_ctx);
    c->idx_scores = zalloc_f((size_t) p.max_ctx / h->kpool + 1);
    c->sel_stride = QW_MIN(p.max_ctx, h->idx_top_k + h->kpool);   // selected cells per token at most
    c->sel = qw_alloc(sizeof(int32_t) * (size_t) c->sel_stride * (size_t) B);
    max_qrow = (size_t) H * 4;
    qscratch_bytes = (size_t) B * max_qrow;
    c->qscratch = qw_alloc(qscratch_bytes);
    c->logits_tmp = zalloc_f((size_t) h->n_vocab);
    const int BU = B * h->n_expert_used;
    c->moe_h = zalloc_f((size_t) BU * h->n_ff_exp);
    c->moe_g = zalloc_f((size_t) BU * h->n_ff_exp);
    c->moe_out = zalloc_f((size_t) BU * E);
    c->moe_q = qw_alloc((size_t) BU * qw_row_bytes(QW_Q8_K, QW_MAX(E, h->n_ff_exp)));
    c->moe_ids = qw_alloc(sizeof(int32_t) * (size_t) BU);
    c->moe_w = zalloc_f((size_t) BU);
    c->ple_emb = zalloc_f((size_t) B * E);
    c->ple_rows = qw_alloc(sizeof(uint32_t) * (size_t) B * h->ple_heads);
    c->hout = zalloc_f((size_t) B * H);
    c->moe = qw_alloc(moe_job_bytes());
    if (p.spec) {
        c->mtp_in = zalloc_f((size_t) B * h->hc * 2 * E);
        c->rec.qkv = zalloc_f((size_t) h->n_layer * QW_REC_T * conv_ch);
        c->rec.raw = zalloc_f((size_t) h->n_layer * QW_REC_T * conv_ch);
        c->rec.bg = zalloc_f((size_t) h->n_layer * QW_REC_T * 2 * h->ssm_vheads);
        c->rec.ple_nrm = zalloc_f((size_t) QW_REC_T * H);
        c->rec.ple_bak = zalloc_f((size_t) (h->ple_conv - 1) * h->ple_ngram * H);
    }
    return c;
}

void qw_ctx_free(qw_ctx *c) {
    if (!c) return;
    const qw_hparams *h = &c->m->hp;
    for (int il = 0; il < h->n_layer_all; il++) {
        qw_free(c->dn[il].conv); qw_free(c->dn[il].S); qw_free(c->dn[il].S2); qw_free(c->dn[il].conv_bak);
        qw_free(c->at[il].K); qw_free(c->at[il].V); qw_free(c->at[il].kraw); qw_free(c->at[il].kpool);
    }
    void *bufs[] = { c->tokens, c->ple_hist, c->R, c->x, c->o, c->xn, c->g, c->lo, c->big, c->big2, c->small,
                     c->attn_out, c->scores, c->idx_scores, c->sel, c->qscratch, c->logits_tmp, c->moe_h, c->moe_g,
                     c->moe_out, c->moe_q, c->moe_ids, c->moe_w, c->ple_emb, c->ple_rows, c->hout, c->mtp_in,
                     c->rec.qkv, c->rec.raw, c->rec.bg, c->rec.ple_nrm, c->rec.ple_bak, c->moe };
    for (size_t i = 0; i < sizeof bufs / sizeof bufs[0]; i++) qw_free(bufs[i]);
    qw_free(c);
}

void qw_ctx_reset(qw_ctx *c) {
    const qw_hparams *h = &c->m->hp;
    const int conv_ch = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner;
    for (int il = 0; il < h->n_layer_all; il++) {
        if (c->dn[il].conv) memset(c->dn[il].conv, 0, sizeof(float) * (size_t) (h->ssm_conv - 1) * conv_ch);
        if (c->dn[il].S) memset(c->dn[il].S, 0, sizeof(float) * (size_t) h->ssm_vheads * h->ssm_state * h->ssm_state);
    }
    memset(c->ple_hist, 0, sizeof(float) * (size_t) (h->ple_conv - 1) * h->ple_ngram * h->hc * h->n_embd);
    c->pos = 0;
    c->ckpt = 0;
}

int qw_ctx_pos(const qw_ctx *c) { return c->pos; }
void qw_ctx_set_tap(qw_ctx *c, qw_tap_fn fn, void *ud) { c->tap = fn; c->tap_ud = ud; }
void qw_ctx_set_prefetch(qw_ctx *c, int on) { c->prefetch = on; }
void qw_ctx_set_route_tap(qw_ctx *c, qw_route_fn fn, void *ud) { c->route_tap = fn; c->route_ud = ud; }
qw_stats *qw_ctx_stats(qw_ctx *c) { return &c->st; }

#define TAP(name, layer, data, per, n) do { if (c->tap) c->tap(c->tap_ud, name, layer, data, per, n); } while (0)

// ---------------------------------------------------------------- hyper-connection mixer

// R [T][hc*E] -> x [T][E]; inject [T][hc] if the mixer has inject rows. The per-stream norms and the
// gated mean run on the pool (per stream, and per slice of E); each value's arithmetic is unchanged.
typedef struct { qw_ctx *c; int T; const float *norm_w; float *x; int slice; } hc_job;

static void hc_norm_task(void *ctx, int task, int thread) {
    const hc_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const int E = h->n_embd, H = h->hc * E;
    const int t = task / h->hc, s = task % h->hc;
    rms_norm(j->c->R + (size_t) t * H + s * E, j->norm_w + s * E, j->c->xn + (size_t) t * H + s * E, E, h->eps);
}

static void hc_gate_task(void *ctx, int task, int thread) {
    const hc_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const int E = h->n_embd, HC = h->hc, H = HC * E;
    const int per = E / j->slice, t = task / j->slice, i0 = (task % j->slice) * per;
    const float inv = 1.0f / (float) HC;
    const float *xn = j->c->xn + (size_t) t * H;
    float *g = j->c->g + (size_t) t * H;
    float *o = j->x + (size_t) t * E;
    for (int s = 0; s < HC; s++) qw_k.sigmoid(per, g + s * E + i0, g + s * E + i0);   // this task's slice, in place
    for (int i = i0; i < i0 + per; i++) {
        float acc = xn[i] * g[i];
        for (int s = 1; s < HC; s++) acc += xn[s * E + i] * g[s * E + i];
        o[i] = acc * inv;
    }
}

static void hc_mix(qw_ctx *c, int T, const float *norm_w, const qw_mat *down, const qw_mat *up, float *x, float *inject) {
    const qw_hparams *h = &c->m->hp;
    const int HC = h->hc, H = HC * h->n_embd, LR = h->hc_lr;
    hc_job hj = { c, T, norm_w, x, QW_MAX(1, QW_MIN(16, 2 * qw_pool_size() / T)) };
    while (h->n_embd % hj.slice) hj.slice--;
    PROF(P_HC_NORM, qw_pool_run(hc_norm_task, &hj, T * HC));
    const int nlo = down->rows;   // LR + HC with inject, LR without
    PROF(P_HC_DOWN, qw_matmul(down, c->xn, T, H, c->lo, nlo, c->qscratch));
    const float inv = 1.0f / (float) HC;
    for (int t = 0; t < T; t++) {
        float *l = c->lo + (size_t) t * nlo;
        for (int i = 0; i < nlo; i++) l[i] *= inv;
        if (inject) for (int s = 0; s < HC; s++) inject[t * HC + s] = l[LR + s];
        qw_vec_silu(LR, l, l);
    }
    // gate = up . silu(lo); up takes the first LR entries of each lo row
    PROF(P_HC_UP, qw_matmul(up, c->lo, T, nlo, c->g, H, c->qscratch));
    PROF(P_HC_GATE, qw_pool_run(hc_gate_task, &hj, T * hj.slice));
}

// R_s += 2 sigmoid(inject_s) * o
typedef struct { qw_ctx *c; const float *o, *inject; } comb_job;
static void comb_task(void *ctx, int task, int thread) {
    const comb_job *j = ctx;
    const int E = j->c->m->hp.n_embd, HC = j->c->m->hp.hc;
    const int t = task / HC, s = task % HC;
    const float w = 2.0f * sigmoidf(j->inject[t * HC + s]);
    float *r = j->c->R + (size_t) t * HC * E + s * E;
    const float *ot = j->o + (size_t) t * E;
    for (int i = 0; i < E; i++) r[i] += ot[i] * w;
}
static void hc_combine(qw_ctx *c, int T, const float *o, const float *inject) {
    comb_job j = { c, o, inject };
    run_tasks(comb_task, &j, T * c->m->hp.hc, T);
}

// ---------------------------------------------------------------- PLE n-gram module

static void ple(qw_ctx *c, int il, int T) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int E = h->n_embd, HC = h->hc, H = HC * E, NH = h->ple_heads;
    double t0 = qw_time();
    for (int t = 0; t < T; t++) {
        const int p = c->pos + t;
        int32_t prev[3];
        for (int s = 1; s < h->ple_ngram; s++) prev[s - 1] = p - s >= 0 ? c->tokens[p - s] : -1;
        qw_ngram_hash(h, c->tokens[p], prev, c->ple_rows + (size_t) t * NH);
    }
    qw_ngram_fetch(c->m->ngram, c->ple_rows, T * NH, c->ple_emb);
    c->st.t_ngram += qw_time() - t0;
    TAP("ple_embd", -1, c->ple_emb, E, T);

    float *key = c->big2;          // [T][H]
    float *value = c->o;           // [T][E]
    MATMUL2(L->ple_key, key, H, L->ple_value, value, E, c->ple_emb, T, E);
    float *gate = c->small;        // [T][HC]
    float *gated = c->g;           // [T][H]
    for (int t = 0; t < T; t++) {
        for (int s = 0; s < HC; s++) {
            float *k = key + (size_t) t * H + s * E;
            float *q = c->xn + (size_t) t * H + s * E;
            rms_norm(k, L->ple_norm_key + s * E, k, E, h->eps);
            rms_norm(c->R + (size_t) t * H + s * E, L->ple_norm_query + s * E, q, E, h->eps);
            float d = 0;
            for (int i = 0; i < E; i++) d += k[i] * q[i];
            d *= 1.0f / sqrtf((float) E);
            const float mag = sqrtf(QW_MAX(fabsf(d), 1e-6f));
            const float sg = d > 0 ? 1.0f : (d < 0 ? -1.0f : 0.0f);
            gate[t * HC + s] = sigmoidf(sg * mag);
            for (int i = 0; i < E; i++) gated[(size_t) t * H + s * E + i] = value[(size_t) t * E + i] * gate[t * HC + s];
        }
    }
    TAP("ple_gate", il, gate, HC, T);

    // normalized values, then the causal depthwise conv over time (kernel K, dilation ngram)
    const int K = h->ple_conv, dil = h->ple_ngram, hist = (K - 1) * dil;
    float *convout = c->xn;   // reuse [T][H]
    for (int t = 0; t < T; t++) {
        float *nrm = key + (size_t) t * H;   // key buffer is free now
        for (int s = 0; s < HC; s++) rms_norm(gated + (size_t) t * H + s * E, L->ple_norm_conv + s * E, nrm + s * E, E, h->eps);
        // history: ple_hist rows 0..hist-1 are the oldest..newest normalized vectors before this token
        for (int ch = 0; ch < H; ch++) {
            double acc = 0;
            for (int k = 0; k < K; k++) {
                const int back = (K - 1 - k) * dil;     // how many steps back
                const float v = back == 0 ? nrm[ch] : c->ple_hist[(size_t) (hist - back) * H + ch];
                // ggml converts the im2col input to f16 for the F16 kernel and sums in double
                acc += (double) (qw_f16_to_f32(L->ple_conv1d[(size_t) ch * K + k]) * qw_f16_to_f32(qw_f32_to_f16(v)));
            }
            convout[(size_t) t * H + ch] = (float) acc;
        }
        qw_vec_silu(H, convout + (size_t) t * H, convout + (size_t) t * H);
        memmove(c->ple_hist, c->ple_hist + H, sizeof(float) * (size_t) (hist - 1) * H);
        memcpy(c->ple_hist + (size_t) (hist - 1) * H, nrm, sizeof(float) * (size_t) H);
        if (c->ckpt) memcpy(c->rec.ple_nrm + (size_t) t * H, nrm, sizeof(float) * (size_t) H);
    }
    TAP("ple_conv_out", il, convout, H, T);
    for (size_t i = 0; i < (size_t) T * H; i++) c->R[i] += gated[i] + convout[i];
}

// ---------------------------------------------------------------- Gated DeltaNet

typedef struct {
    qw_ctx *c;
    int il, T;
    const float *qkv;    // [T][conv_ch] after conv + silu
    const float *beta, *gexp;   // [T][vheads]
    float *out;          // [T][vheads*state] (NULL: replay, state only)
    const float *src;    // state the first token reads ([vheads][S][S]); the result goes to dst
    float *dst;
    int ld_bg;           // stride of beta/gexp rows (vheads, or 2*vheads in the replay records)
} dn_job;

// One token of one head: M = decay*Msrc; delta = (v - M k) beta; M += k delta^T; out = M q / sqrt(S).
// Same operations as ggml's gated_delta_net (f32 dots, fused multiply-add updates). Msrc may equal M.
// One gated delta rule step for one head: M = decay * Msrc; then per row r, with delta_r = (v_r - M_r.k) * beta,
// M_r += delta_r * k; out_r = M_r.q / sqrt(S). Each row depends only on itself, so all four steps run on one
// row while it is in L1: one sweep of the 64 KB state instead of four. Every value is computed by the same
// operations in the same order as the four-sweep form (tests/test_units.c checks with memcmp).
void qw_dn_step(int S, const float *Msrc, float *M, const float *q, const float *k, const float *v,
                float beta, float decay, float *out) {
    const qw_dot_fn dot = qw_k.dot[QW_F32];
    const float scale = 1.0f / sqrtf((float) S);
    for (int r = 0; r < S; r++) {
        const float *src = Msrc + (size_t) r * S;
        float *row = M + (size_t) r * S;
        for (int i = 0; i < S; i++) row[i] = src[i] * decay;
        const float d = (v[r] - dot(S, row, k)) * beta;
        for (int i = 0; i < S; i++) row[i] = fmaf(k[i], d, row[i]);
        if (out) out[r] = dot(S, row, q) * scale;
    }
}

static void dn_head_task(void *ctx, int hv, int thread) {
    const dn_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const int S = h->ssm_state, NV = h->ssm_vheads, NK = h->ssm_groups;
    const int conv_ch = 2 * NK * S + h->ssm_inner;
    const size_t hs = (size_t) hv * S * S;
    const int hk = hv % NK;
    for (int t = 0; t < j->T; t++) {
        const float *q = j->qkv + (size_t) t * conv_ch + hk * S;
        const float *k = j->qkv + (size_t) t * conv_ch + NK * S + hk * S;
        const float *v = j->qkv + (size_t) t * conv_ch + 2 * NK * S + hv * S;
        qw_dn_step(S, (t == 0 ? j->src : j->dst) + hs, j->dst + hs, q, k, v, j->beta[t * j->ld_bg + hv], j->gexp[t * j->ld_bg + hv],
                j->out ? j->out + (size_t) t * NV * S + hv * S : NULL);
    }
}

// conv over time for a slice of channels (all tokens, in order: the state carries between them)
typedef struct { qw_ctx *c; int il, T; float *qkvz, *qkv, *ba, *beta, *gexp, *core; int slice; } dnp_job;
static void dn_conv_task(void *ctx, int task, int thread) {
    const dnp_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const qw_layer *L = &j->c->m->layers[j->il];
    const int conv_ch = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner, KC = h->ssm_conv;
    const int ldz = conv_ch + h->ssm_inner, per = conv_ch / j->slice;
    float *st = j->c->dn[j->il].conv;
    const size_t rec0 = (size_t) j->il * QW_REC_T;
    float raw[16];
    for (int t = 0; t < j->T; t++) {
        float *row = j->qkvz + (size_t) t * ldz;
        if (j->c->ckpt) memcpy(j->c->rec.raw + (rec0 + t) * conv_ch + task * per, row + task * per, sizeof(float) * (size_t) per);
        for (int ch = task * per; ch < (task + 1) * per; ch++) {
            const float *w = L->conv1d + (size_t) ch * KC;
            const float cur = row[ch];
            float acc = 0;
            for (int k = 0; k < KC - 1; k++) { raw[k] = st[(size_t) k * conv_ch + ch]; acc += w[k] * raw[k]; }
            acc += w[KC - 1] * cur;
            for (int k = 0; k < KC - 2; k++) st[(size_t) k * conv_ch + ch] = raw[k + 1];
            st[(size_t) (KC - 2) * conv_ch + ch] = cur;
            j->qkv[(size_t) t * conv_ch + ch] = acc;   // compact [T][conv_ch] copy for the head tasks
        }
    }
}
// silu of a slice of one token's row; slices are multiples of 8 so every value takes the same path
static void dn_silu_task(void *ctx, int task, int thread) {
    const dnp_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const int conv_ch = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner, per = conv_ch / j->slice;
    float *r = j->qkv + (size_t) (task / j->slice) * conv_ch + (task % j->slice) * per;
    qw_vec_silu(per, r, r);
}
// L2-normalize q and k per head: rms_norm(eps/S) / sqrt(S); beta = sigmoid, decay = exp(softplus(alpha + dt_bias) * a)
static void dn_norm_task(void *ctx, int t, int thread) {
    const dnp_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const qw_layer *L = &j->c->m->layers[j->il];
    const int S = h->ssm_state, NK = h->ssm_groups, NV = h->ssm_vheads, conv_ch = 2 * NK * S + h->ssm_inner;
    float *row = j->qkv + (size_t) t * conv_ch;
    for (int hh = 0; hh < 2 * NK; hh++) {
        float *v = row + hh * S;
        rms_norm(v, NULL, v, S, h->eps / (float) S);
        const float r = 1.0f / sqrtf((float) S);
        for (int i = 0; i < S; i++) v[i] *= r;
    }
    for (int v = 0; v < NV; v++) {
        j->beta[t * NV + v] = sigmoidf(j->ba[t * 2 * NV + v]);
        j->gexp[t * NV + v] = expf(softplusf(j->ba[t * 2 * NV + NV + v] + L->dt_bias[v]) * L->ssm_a[v]);
    }
}
// gated norm: rms(out_h) * w * sigmoid(z_h), per (token, head)
static void dn_gate_task(void *ctx, int task, int thread) {
    const dnp_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const qw_layer *L = &j->c->m->layers[j->il];
    const int S = h->ssm_state, NV = h->ssm_vheads, conv_ch = 2 * h->ssm_groups * S + h->ssm_inner, ldz = conv_ch + h->ssm_inner;
    const int t = task / NV, v = task % NV;
    float *oh = j->core + (size_t) t * NV * S + v * S;
    const float *z = j->qkvz + (size_t) t * ldz + conv_ch + v * S;
    rms_norm(oh, L->ssm_norm, oh, S, h->eps);
    mul_sigmoid(S, oh, z);
}

static void deltanet(qw_ctx *c, int il, int T, const float *x, float *o) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int E = h->n_embd, S = h->ssm_state, NV = h->ssm_vheads, NK = h->ssm_groups;
    const int conv_ch = 2 * NK * S + h->ssm_inner;
    const int ldz = conv_ch + h->ssm_inner;
    float *qkvz = c->big;                 // [T][conv_ch + inner]
    float *ba = c->small;                 // [T][2*NV]
    PROF(P_DN_IN, MATMUL2(L->qkv_gate, qkvz, ldz, L->beta_alpha, ba, 2 * NV, x, T, E));

    double t0 = qw_time();
    TAP("linear_attn_qkvz", il, qkvz, ldz, T);
    // conv (keeps the last KC-1 raw inputs as state) into the compact copy big2 [T][conv_ch], then silu,
    // then the q/k norms and beta/decay; on the pool for batches
    float *qkv = c->big2;
    float *beta = c->lo, *gexp = c->lo + T * NV;   // lo has room: B*(LR+HC) >= 2*B*NV
    const size_t rec0 = (size_t) il * QW_REC_T;
    dnp_job pj = { c, il, T, qkvz, qkv, ba, beta, gexp, c->g, T >= 4 ? 64 : 1 };
    run_tasks(dn_conv_task, &pj, pj.slice, T);
    TAP("conv_output_raw", il, qkv, conv_ch, T);
    pj.slice = T >= 4 ? 4 : 1;
    run_tasks(dn_silu_task, &pj, T * pj.slice, T);
    TAP("conv_output_silu", il, qkv, conv_ch, T);
    run_tasks(dn_norm_task, &pj, T, T);
    TAP("beta_sigmoid", il, beta, NV, T);
    if (c->ckpt) {
        memcpy(c->rec.qkv + rec0 * conv_ch, qkv, sizeof(float) * (size_t) T * conv_ch);
        for (int t = 0; t < T; t++) {
            memcpy(c->rec.bg + (rec0 + t) * 2 * NV, beta + t * NV, sizeof(float) * (size_t) NV);
            memcpy(c->rec.bg + (rec0 + t) * 2 * NV + NV, gexp + t * NV, sizeof(float) * (size_t) NV);
        }
    }
    float *core = c->g;                    // [T][NV*S]
    // with a checkpoint open, the state is read from bank S and written to bank S2, so S stays intact
    dn_job j = { c, il, T, qkv, beta, gexp, core, c->dn[il].S, c->ckpt ? c->dn[il].S2 : c->dn[il].S, NV };
    PROF(P_DN_CORE, qw_pool_run(dn_head_task, &j, NV));
    c->st.t_deltanet += qw_time() - t0;
    TAP("attn_output", il, core, NV * S, T);

    run_tasks(dn_gate_task, &pj, T * NV, T);
    TAP("final_output", il, core, NV * S, T);
    PROF(P_DN_OUT, MATMUL(L->ssm_out, core, T, NV * S, o, E));
    TAP("linear_attn_out", il, o, E, T);
}

// ---------------------------------------------------------------- Qwen Sparse Attention

typedef struct {
    qw_ctx *c;
    int il, T;
    const float *q;      // [T][n_head][head_dim] normed, roped
    float *out;          // [T][n_head*head_dim]
} at_job;

// select the cells token p attends to: all visible cells when the visible complete blocks fit the
// budget, else the top blocks by indexer score plus the incomplete tail block
static int qsa_select(qw_ctx *c, int il, int p, const float *iq, int32_t *sel) {
    const qw_hparams *h = &c->m->hp;
    const int KP = h->kpool, D = h->idx_dim;
    const int n_complete = (p + 1) / KP;
    const int budget = h->idx_top_k / KP;
    if (n_complete <= budget) {
        for (int i = 0; i <= p; i++) sel[i] = i;
        return p + 1;
    }
    // score every complete block: sum over heads of relu(q_h . k_b) / sqrt(D)
    const qw_f16 *kp = c->at[il].kpool;
    float *sc = c->idx_scores;
    const float w = 1.0f / sqrtf((float) D);
    for (int b = 0; b < n_complete; b++) {
        float kb[256];
        for (int i = 0; i < D; i++) kb[i] = qw_f16_to_f32(kp[(size_t) b * D + i]);
        float s = 0;
        for (int hh = 0; hh < h->idx_heads; hh++) {
            float d = 0;
            for (int i = 0; i < D; i++) d += iq[hh * D + i] * kb[i];
            s += QW_MAX(d, 0.0f) * w;
        }
        sc[b] = s;
    }
    // top `budget` blocks: partial selection by threshold (nth_element)
    // simple approach: find the budget-th largest score with a copy + quickselect
    float *tmp = c->scores + (size_t) (qw_pool_size() - 1) * c->p.max_ctx;   // last thread's buffer is free here
    memcpy(tmp, sc, sizeof(float) * (size_t) n_complete);
    int lo = 0, hi = n_complete - 1, kth = budget - 1;   // kth largest, descending order
    while (lo < hi) {
        float pivot = tmp[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (tmp[i] > pivot) i++;
            while (tmp[j] < pivot) j--;
            if (i <= j) { float t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t; i++; j--; }
        }
        if (kth <= j) hi = j; else if (kth >= i) lo = i; else break;
    }
    const float thr = tmp[kth];
    int n = 0, taken = 0, n_above = 0;
    for (int b = 0; b < n_complete; b++) n_above += sc[b] > thr;
    int ties_allowed = budget - n_above;
    for (int b = 0; b < n_complete && taken < budget; b++) {
        if (sc[b] > thr || (sc[b] == thr && ties_allowed-- > 0)) {
            for (int i = 0; i < KP; i++) sel[n++] = b * KP + i;
            taken++;
        }
    }
    for (int i = n_complete * KP; i <= p; i++) sel[n++] = i;
    return n;
}

// one task per (token, query head). sel: NULL when every cell 0..p is visible (dense), else
// [T][max_ctx] selected cells with counts n_sel[T].
typedef struct { at_job *j; int pos0; const int32_t *sel; const int *n_sel; } at_all;

static void at_head_task(void *ctx, int task, int thread) {
    const at_all *a = ctx;
    const at_job *j = a->j;
    qw_ctx *c = j->c;
    const qw_hparams *h = &c->m->hp;
    const int D = h->head_dim, NH = h->n_head, NKV = h->n_head_kv, group = NH / NKV;
    const int t = task / NH, hq = task % NH, hk = hq / group;
    const int n_sel = a->sel ? a->n_sel[t] : a->pos0 + t + 1;
    const int32_t *sel = a->sel ? a->sel + (size_t) t * c->sel_stride : NULL;
    const float *q = j->q + ((size_t) t * NH + hq) * D;
    const qw_f16 *K = c->at[j->il].K, *V = c->at[j->il].V;
    float *sc = c->scores + (size_t) thread * c->p.max_ctx;
    const float scale = 1.0f / sqrtf((float) D);
    // llama.cpp's CPU flash attention converts Q to f16 before the dot products
    qw_f16 qh[512];
    for (int i = 0; i < D; i++) qh[i] = qw_f32_to_f16(q[i]);
    const qw_dot_fn dot = qw_k.dot[QW_F16];
    float mx = -INFINITY;
    for (int n = 0; n < n_sel; n++) {
        const int cell = sel ? sel[n] : n;
        sc[n] = dot(D, K + ((size_t) cell * NKV + hk) * D, qh) * scale;
        if (sc[n] > mx) mx = sc[n];
    }
    float sum = 0;
    for (int n = 0; n < n_sel; n++) { sc[n] = expf(sc[n] - mx); sum += sc[n]; }
    float acc[512] = {0};
    for (int n = 0; n < n_sel; n++) {
        const int cell = sel ? sel[n] : n;
        qw_k.axpy_f16(D, acc, V + ((size_t) cell * NKV + hk) * D, sc[n]);
    }
    float *out = j->out + ((size_t) t * NH + hq) * D;
    const float inv = 1.0f / sum;
    for (int i = 0; i < D; i++) out[i] = acc[i] * inv;
}

static void qsa(qw_ctx *c, int il, int T, int pos0, const float *x, float *o) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    attn_state *A = &c->at[il];
    const int E = h->n_embd, D = h->head_dim, NH = h->n_head, NKV = h->n_head_kv, ID = h->idx_dim, KP = h->kpool;
    float *qg = c->big;                                 // [T][2*NH*D]
    float *kv = c->big2;                                // [T][2*NKV*D]: k then v
    float *idxq = c->g;                                 // [T][idx_heads*ID]
    float *idxk = c->xn;                                // [T][ID]
    {   // the five projections of x in one dispatch
        const qw_mat *w[5] = { &L->wq, &L->wk, &L->wv, &L->idx_q, &L->idx_k };
        float *y[5] = { qg, kv, kv + NKV * D, idxq, idxk };
        const int ld[5] = { 2 * NH * D, 2 * NKV * D, 2 * NKV * D, h->idx_heads * ID, ID };
        qw_matmul_multi(5, w, x, T, E, y, ld, c->qscratch);
    }

    double t0 = qw_time();
    float *q = c->attn_out;                             // [T][NH*D] attention output
    float *qn = c->xn + (size_t) T * ID;                // [T][NH][D] normed, roped queries (after idxk)
    for (int t = 0; t < T; t++) {
        const int p = pos0 + t;
        for (int hh = 0; hh < NH; hh++) {
            float *dst = qn + ((size_t) t * NH + hh) * D;
            rms_norm(qg + (size_t) t * 2 * NH * D + hh * 2 * D, L->q_norm, dst, D, h->eps);
            rope(dst, h->n_rot, p, h->rope_base);
        }
        for (int hh = 0; hh < NKV; hh++) {
            float *k = kv + (size_t) t * 2 * NKV * D + hh * D;
            rms_norm(k, L->k_norm, k, D, h->eps);
            rope(k, h->n_rot, p, h->rope_base);
            const float *v = kv + (size_t) t * 2 * NKV * D + NKV * D + hh * D;
            for (int i = 0; i < D; i++) {
                A->K[((size_t) p * NKV + hh) * D + i] = qw_f32_to_f16(k[i]);
                A->V[((size_t) p * NKV + hh) * D + i] = qw_f32_to_f16(v[i]);
            }
        }
        // indexer: cache the raw key; when a block completes, pool it
        for (int i = 0; i < ID; i++) A->kraw[(size_t) p * ID + i] = qw_f32_to_f16(idxk[(size_t) t * ID + i]);
        if ((p + 1) % KP == 0) {
            const int b = p / KP;
            float pk[256];
            for (int i = 0; i < ID; i++) {
                float s = qw_f16_to_f32(A->kraw[(size_t) (b * KP) * ID + i]);
                for (int m = 1; m < KP; m++) s += qw_f16_to_f32(A->kraw[(size_t) (b * KP + m) * ID + i]);
                pk[i] = s * (1.0f / (float) KP);
            }
            rms_norm(pk, L->idx_k_norm, pk, ID, h->eps);
            rope(pk, h->n_rot, b * KP, h->rope_base);
            for (int i = 0; i < ID; i++) A->kpool[(size_t) b * ID + i] = qw_f32_to_f16(pk[i]);
        }
        float *iq = idxq + (size_t) t * h->idx_heads * ID;
        for (int hh = 0; hh < h->idx_heads; hh++) {
            rms_norm(iq + hh * ID, L->idx_q_norm, iq + hh * ID, ID, h->eps);
            rope(iq + hh * ID, h->n_rot, p, h->rope_base);
        }
    }
    // selection per token (dense while the visible blocks fit the budget), then every (token, head) at once
    at_job j = { c, il, T, qn, q };
    int dense = 1, n_sel[QW_MAX_BATCH];
    for (int t = 0; t < T; t++) dense &= (pos0 + t + 1) / KP <= h->idx_top_k / KP;
    if (!dense)
        for (int t = 0; t < T; t++)
            n_sel[t] = qsa_select(c, il, pos0 + t, idxq + (size_t) t * h->idx_heads * ID, c->sel + (size_t) t * c->sel_stride);
    at_all a = { &j, pos0, dense ? NULL : c->sel, n_sel };
    qw_pool_run(at_head_task, &a, T * NH);
    // gate with sigmoid(gate) and project
    for (int t = 0; t < T; t++)
        for (int hh = 0; hh < NH; hh++) {
            float *out = q + ((size_t) t * NH + hh) * D;
            const float *gate = qg + (size_t) t * 2 * NH * D + hh * 2 * D + D;
            mul_sigmoid(D, out, gate);
        }
    c->st.t_attn += qw_time() - t0;
    MATMUL(L->wo, q, T, NH * D, o, E);
    TAP("attn_output", il, o, E, T);
}

// ---------------------------------------------------------------- MoE

// Routed experts are computed per expert, not per token: the tokens routed to one expert are grouped,
// and each weight row is applied to all of them while it sits in L1. Every output is still one dot
// product of the same row and the same activations, so the result does not depend on the grouping.
#define MOE_MAXA (QW_MAX_BATCH * 8)
typedef struct moe_job {
    qw_ctx *c;
    int il;
    int n_assign;                 // T * n_used
    // unique experts of this layer call and the assignments (token slots) of each
    int n_u;
    int u_id[MOE_MAXA], u_first[MOE_MAXA + 1], u_assign[MOE_MAXA];
    const uint8_t *u_blob[MOE_MAXA];
    const uint8_t *xq;            // quantized inputs per token [T][qrow]
    size_t qrow;
    size_t hq_row;                // quantized h row bytes
    int phase;                    // 0 gate/up, 1 down
    // the current wave: experts whose blobs are ready; each split into row chunks by its token count
    int n_list, list[MOE_MAXA];
    int task_first[MOE_MAXA + 1], chunk[MOE_MAXA];
    int act[MOE_MAXA], vd;        // assignments of the wave for swiglu + quantize
} moe_job;

static size_t moe_job_bytes(void) { return sizeof(moe_job); }

static void moe_task(void *ctx, int task, int thread) {
    moe_job *j = ctx;
    qw_ctx *c = j->c;
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[j->il];
    const int U = h->n_expert_used, F = h->n_ff_exp, E = h->n_embd;
    const int rows = j->phase == 0 ? F : E;
    int w = 0;   // wave entry owning this task (few entries: linear scan)
    while (task >= j->task_first[w + 1]) w++;
    const int u = j->list[w];
    const int r0 = (task - j->task_first[w]) * j->chunk[w], r1 = QW_MIN(rows, r0 + j->chunk[w]);
    const uint8_t *blob = j->u_blob[u];
    const int *as = j->u_assign + j->u_first[u], na = j->u_first[u + 1] - j->u_first[u];
    // each weight row against the expert's tokens, 4 at a time (bit-identical to one dot per token)
    if (j->phase == 0) {
        for (int r = r0; r < r1; r++) {
            const uint8_t *wg = blob + L->ex_gate.offset + (size_t) r * L->ex_gate.row_bytes;
            const uint8_t *wu = blob + L->ex_up.offset + (size_t) r * L->ex_up.row_bytes;
            for (int i = 0; i < na; i += 4) {
                const int nx = QW_MIN(4, na - i);
                const void *xs[4];
                float og[4], ou[4];
                for (int k = 0; k < nx; k++) xs[k] = j->xq + (size_t) (as[i + k] / U) * j->qrow;
                qw_dotn(L->ex_gate.type, E, wg, xs, nx, og);
                qw_dotn(L->ex_up.type, E, wu, xs, nx, ou);
                for (int k = 0; k < nx; k++) { c->moe_g[(size_t) as[i + k] * F + r] = og[k]; c->moe_h[(size_t) as[i + k] * F + r] = ou[k]; }
            }
        }
    } else {
        for (int r = r0; r < r1; r++) {
            const uint8_t *wd = blob + L->ex_down.offset + (size_t) r * L->ex_down.row_bytes;
            for (int i = 0; i < na; i += 4) {
                const int nx = QW_MIN(4, na - i);
                const void *xs[4];
                float od[4];
                for (int k = 0; k < nx; k++) xs[k] = c->moe_q + (size_t) as[i + k] * j->hq_row;
                qw_dotn(L->ex_down.type, F, wd, xs, nx, od);
                for (int k = 0; k < nx; k++) c->moe_out[(size_t) as[i + k] * E + r] = od[k];
            }
        }
    }
}

// split the wave's experts into tasks of about equal work (rows x tokens)
static int moe_plan(moe_job *j, int rows, int min_rows) {
    const int nth = qw_pool_size();
    long work = 0;
    for (int w = 0; w < j->n_list; w++) work += (long) rows * (j->u_first[j->list[w] + 1] - j->u_first[j->list[w]]);
    const long target = QW_MAX(1, work / (nth * 4));
    int n = 0;
    for (int w = 0; w < j->n_list; w++) {
        const int na = j->u_first[j->list[w] + 1] - j->u_first[j->list[w]];
        int ch = (int) QW_MAX((long) min_rows, target / na);
        ch = QW_MIN(ch, rows);
        j->chunk[w] = ch;
        j->task_first[w] = n;
        n += (rows + ch - 1) / ch;
    }
    j->task_first[j->n_list] = n;
    return n;
}

static void moe_act_task(void *ctx, int i, int thread) {
    moe_job *j = ctx;
    qw_ctx *c = j->c;
    const int F = c->m->hp.n_ff_exp, a = j->act[i];
    float *g = c->moe_g + (size_t) a * F;
    qw_vec_swiglu(F, g, g, c->moe_h + (size_t) a * F);
    qw_quantize_act(j->vd, g, c->moe_q + (size_t) a * j->hq_row, F);
}

// gate/up, swiglu + quantize, down for the experts in j->list (their blobs set in u_blob)
static void moe_compute(qw_ctx *c, moe_job *j) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[j->il];
    const int F = h->n_ff_exp, E = h->n_embd;
    const int vd = qw_vec_dot_type(L->ex_down.type);
    j->phase = 0;
    int nt = moe_plan(j, F, 16);
    PROF(P_MOE_GU, qw_pool_run(moe_task, j, nt));
    // swiglu + quantize per assignment of this wave
    int na = 0;
    for (int w = 0; w < j->n_list; w++)
        for (int i = j->u_first[j->list[w]]; i < j->u_first[j->list[w] + 1]; i++) j->act[na++] = j->u_assign[i];
    j->vd = vd;
    PROF(P_MOE_ACT, run_tasks(moe_act_task, j, na, na));
    j->phase = 1;
    nt = moe_plan(j, E, 32);
    PROF(P_MOE_DOWN, qw_pool_run(moe_task, j, nt));
}

// Decode: everything was requested; compute in waves. Every expert already in RAM runs at once, then
// whatever has arrived from the SSD meanwhile, waiting only when nothing is ready (mmap: one wave).
static void moe_waves(qw_ctx *c, moe_job *j, int il) {
    uint8_t done[MOE_MAXA] = { 0 };
    int remaining = j->n_u;
    while (remaining) {
        j->n_list = 0;
        for (int u = 0; u < j->n_u; u++) {
            if (done[u]) continue;
            const uint8_t *b = qw_experts_try(c->m->experts, il, j->u_id[u]);
            if (b) { j->u_blob[u] = b; j->list[j->n_list++] = u; }
        }
        if (!j->n_list) {
            const double tw = qw_time();
            for (int u = 0; u < j->n_u; u++)
                if (!done[u]) { j->u_blob[u] = qw_experts_get(c->m->experts, il, j->u_id[u]); j->list[j->n_list++] = u; break; }
            c->st.t_experts_wait += qw_time() - tw;
        }
        moe_compute(c, j);
        for (int w = 0; w < j->n_list; w++) done[j->list[w]] = 1;
        remaining -= j->n_list;
    }
}

// Prefill with experts on the SSD: cached experts run first; the misses are read in ascending file
// order through the bypass ring, half of it loading while the other half is computed.
static void moe_stream(qw_ctx *c, moe_job *j, int il) {
    qw_experts *X = c->m->experts;
    int hit[MOE_MAXA], miss[MOE_MAXA], nh = 0, nm = 0;
    for (int u = 0; u < j->n_u; u++) {
        if (qw_experts_cached(X, il, j->u_id[u])) hit[nh++] = u;
        else miss[nm++] = u;
    }
    // sort misses by expert id = file offset
    for (int a = 1; a < nm; a++) { int v = miss[a], b = a; while (b > 0 && j->u_id[miss[b - 1]] > j->u_id[v]) { miss[b] = miss[b - 1]; b--; } miss[b] = v; }
    int ids[MOE_MAXA];
    for (int i = 0; i < nh; i++) ids[i] = j->u_id[hit[i]];
    qw_experts_request_bypass(X, il, ids, nh);
    int issued = 0;
    // issue the next misses: at most half the ring at a time, and only into free ring slots
    #define ISSUE() do { \
        const int n_ = QW_MIN(QW_MIN(12, nm - issued), qw_experts_bypass_free(X)); \
        for (int i_ = 0; i_ < n_; i_++) ids[i_] = j->u_id[miss[issued + i_]]; \
        qw_experts_request_bypass(X, il, ids, n_); \
        issued += n_; } while (0)
    ISSUE();
    // cached experts while the first misses load
    j->n_list = 0;
    for (int i = 0; i < nh; i++) { j->u_blob[hit[i]] = qw_experts_get(X, il, j->u_id[hit[i]]); j->list[j->n_list++] = hit[i]; }
    if (j->n_list) moe_compute(c, j);
    for (int i = 0; i < nh; i++) qw_experts_unpin(X, il, j->u_id[hit[i]]);
    for (int done = 0; done < nm;) {
        ISSUE();   // keep the next group loading while this one is computed
        const int n = QW_MIN(12, issued - done);
        QW_ASSERT(n > 0);
        const double tw = qw_time();
        j->n_list = 0;
        for (int i = 0; i < n; i++) { const int u = miss[done + i]; j->u_blob[u] = qw_experts_get(X, il, j->u_id[u]); j->list[j->n_list++] = u; }
        c->st.t_experts_wait += qw_time() - tw;
        moe_compute(c, j);
        for (int i = 0; i < n; i++) qw_experts_unpin(X, il, j->u_id[miss[done + i]]);
        done += n;
    }
    #undef ISSUE
}

static void route(qw_ctx *c, int il, int T, const float *x) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int NE = h->n_expert, U = h->n_expert_used, E = h->n_embd;
    float *logits = c->small;   // [T][NE] (B*512 >= T*256)
    MATMUL(L->router, x, T, E, logits, NE);
    TAP("ffn_moe_logits", il, logits, NE, T);
    for (int t = 0; t < T; t++) {
        float *l = logits + (size_t) t * NE;
        float mx = l[0];
        for (int e = 1; e < NE; e++) mx = QW_MAX(mx, l[e]);
        const double sum = qw_k.softmax_exp(NE, l, l, mx);
        const float inv = (float) (1.0 / sum);
        for (int e = 0; e < NE; e++) l[e] *= inv;
        // top U, descending
        int32_t *ids = c->moe_ids + t * U;
        float *w = c->moe_w + t * U;
        for (int k = 0; k < U; k++) {
            int best = -1;
            for (int e = 0; e < NE; e++) {
                int used = 0;
                for (int q = 0; q < k; q++) used |= ids[q] == e;
                if (!used && (best < 0 || l[e] > l[best])) best = e;
            }
            ids[k] = best;
            w[k] = l[best];
        }
        float ws = 0;
        for (int k = 0; k < U; k++) ws += w[k];
        ws = QW_MAX(ws, 6.103515625e-5f);
        for (int k = 0; k < U; k++) w[k] /= ws;
    }
}

// Predict layer il's experts from the previous layer's FFN input (its router applied early) and start
// reading the PREFETCH_N most likely ones that are not cached. A wrong guess costs one wasted read and
// competes with real requests for the SSD, so only the highest-scoring misses are worth it.
#define PREFETCH_N 3
static void prefetch_next(qw_ctx *c, int il, int T, const float *x) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int NE = h->n_expert, U = h->n_expert_used, E = h->n_embd;
    float *logits = c->small + (size_t) T * NE;   // past route()'s logits
    if ((size_t) 2 * T * NE > (size_t) c->p.max_batch * 512) T = c->p.max_batch * 512 / (2 * NE);
    MATMUL(L->router, x, T, E, logits, NE);
    // candidates: each token's top U, ranked by logit (softmax is monotonic per token)
    int cand[MOE_MAXA], nc = 0;
    float score[MOE_MAXA];
    for (int t = 0; t < T; t++) {
        float *l = logits + (size_t) t * NE;
        for (int k = 0; k < U; k++) {
            int best = 0;
            for (int e = 1; e < NE; e++) if (l[e] > l[best]) best = e;
            const float sc = l[best];
            l[best] = -INFINITY;
            int dup = -1;
            for (int q = 0; q < nc; q++) if (cand[q] == best) dup = q;
            if (dup >= 0) { if (sc > score[dup]) score[dup] = sc; continue; }
            cand[nc] = best; score[nc++] = sc;
        }
    }
    int ids[PREFETCH_N], n = 0;
    while (n < PREFETCH_N) {
        int b = -1;
        for (int q = 0; q < nc; q++) if (cand[q] >= 0 && (b < 0 || score[q] > score[b])) b = q;
        if (b < 0) break;
        if (!qw_experts_cached(c->m->experts, il, cand[b])) ids[n++] = cand[b];
        cand[b] = -1;
    }
    if (n) qw_experts_prefetch(c->m->experts, il, ids, n);
}

// per-token MoE steps: 0 shared-expert swiglu, 1 shared gate, 2 input quantize, 3 weighted sum
typedef struct { qw_ctx *c; int il; const float *x; float *o, *sh_g, *sh_u; int phase, vt; size_t qrow; } moe_tok_job;
static void moe_tok_task(void *ctx, int t, int thread) {
    const moe_tok_job *j = ctx;
    qw_ctx *c = j->c;
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[j->il];
    const int E = h->n_embd, U = h->n_expert_used, FS = h->n_ff_shexp;
    float *ot = j->o + (size_t) t * E;
    if (j->phase == 0) {
        qw_vec_swiglu(FS, j->sh_g + (size_t) t * FS, j->sh_g + (size_t) t * FS, j->sh_u + (size_t) t * FS);
    } else if (j->phase == 1) {
        const float sgate = sigmoidf(qw_k.dot[QW_F32](E, L->sh_gate_inp, j->x + (size_t) t * E));
        for (int i = 0; i < E; i++) ot[i] *= sgate;
    } else if (j->phase == 2) {
        qw_quantize_act(j->vt, j->x + (size_t) t * E, c->qscratch + (size_t) t * j->qrow, E);
    } else {
        float acc[4096];
        for (int i = 0; i < E; i++) acc[i] = c->moe_out[(size_t) (t * U) * E + i] * c->moe_w[t * U];
        for (int k = 1; k < U; k++) {
            const float *eo = c->moe_out + (size_t) (t * U + k) * E;
            const float w = c->moe_w[t * U + k];
            for (int i = 0; i < E; i++) acc[i] += eo[i] * w;
        }
        for (int i = 0; i < E; i++) ot[i] = acc[i] + ot[i];
    }
}

static void moe(qw_ctx *c, int il, int T, const float *x, float *o) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int U = h->n_expert_used, F = h->n_ff_exp, E = h->n_embd;
    PROF(P_MOE_ROUTE, route(c, il, T, x));
    if (c->route_tap) c->route_tap(c->route_ud, il, c->moe_ids, c->moe_w, U, T);

    double t0 = qw_time();
    // decode: ask for all experts of all tokens at once (one I/O per missing blob); prefill streams below
    const int stream = T >= QW_STREAM_MIN_T && qw_experts_direct(c->m->experts);
    // in an MTP verify (checkpoint open) only token 0 is certain: the drafts' uses count once accepted
    if (!stream && c->ckpt) qw_experts_request_spec(c->m->experts, il, c->moe_ids, T * U, U);
    else if (!stream) qw_experts_request(c->m->experts, il, c->moe_ids, T * U);
    if (c->prefetch && !stream && il + 1 < h->n_layer) prefetch_next(c, il + 1, T, x);

    // shared expert while the routed ones load
    float *sh_g = c->big, *sh_u = c->big + (size_t) T * h->n_ff_shexp;
    MATMUL2(L->sh_gate, sh_g, h->n_ff_shexp, L->sh_up, sh_u, h->n_ff_shexp, x, T, E);
    moe_tok_job mt = { c, il, x, o, sh_g, sh_u, 0, 0, 0 };
    run_tasks(moe_tok_task, &mt, T, T);
    TAP("ffn_swiglu", il, sh_g, h->n_ff_shexp, T);
    MATMUL(L->sh_down, sh_g, T, h->n_ff_shexp, o, E);
    TAP("ffn_shexp", il, o, E, T);
    mt.phase = 1;
    run_tasks(moe_tok_task, &mt, T, T);
    TAP("ffn_shexp_gated", il, o, E, T);

    moe_job *j = c->moe;   // too big for the stack
    j->c = c; j->il = il; j->n_assign = T * U;
    QW_ASSERT(j->n_assign <= MOE_MAXA);
    // group assignments by expert, experts in order of first use
    {
        int16_t slot[1024];
        QW_ASSERT(h->n_expert <= 1024);
        for (int e = 0; e < h->n_expert; e++) slot[e] = -1;
        int cnt[MOE_MAXA];
        j->n_u = 0;
        for (int a = 0; a < j->n_assign; a++) {
            const int e = c->moe_ids[a];
            if (slot[e] < 0) { slot[e] = (int16_t) j->n_u; j->u_id[j->n_u] = e; cnt[j->n_u++] = 0; }
            cnt[slot[e]]++;
        }
        j->u_first[0] = 0;
        for (int u = 0; u < j->n_u; u++) j->u_first[u + 1] = j->u_first[u] + cnt[u];
        int fill[MOE_MAXA];
        for (int u = 0; u < j->n_u; u++) fill[u] = j->u_first[u];
        for (int a = 0; a < j->n_assign; a++) j->u_assign[fill[slot[c->moe_ids[a]]]++] = a;
    }

    // quantize token inputs for gate/up (all expert gate/up types take Q8_K)
    const int vt = qw_vec_dot_type(L->ex_gate.type);
    QW_ASSERT(vt == qw_vec_dot_type(L->ex_up.type));
    j->qrow = qw_row_bytes(vt, E);
    mt.phase = 2;
    mt.vt = vt; mt.qrow = j->qrow;
    run_tasks(moe_tok_task, &mt, T, T);
    j->xq = c->qscratch;
    const int vd = qw_vec_dot_type(L->ex_down.type);
    j->hq_row = qw_row_bytes(vd, F);

    if (stream) moe_stream(c, j, il);
    else moe_waves(c, j, il);
    TAP("ffn_moe_swiglu", il, c->moe_g, F * U, T);
    if (!stream) qw_experts_release(c->m->experts, il);
    TAP("ffn_moe_down", il, c->moe_out, E * U, T);

    // weighted sum in slot order, then add the shared expert (llama.cpp: moe_out + shexp)
    mt.phase = 3;
    PROF(P_MOE_SUM, run_tasks(moe_tok_task, &mt, T, T));
    c->st.t_moe += qw_time() - t0;
}

// ---------------------------------------------------------------- forward

int qw_forward(qw_ctx *c, const int32_t *tokens, int T, float *logits, const uint8_t *want) {
    const qw_model *m = c->m;
    const qw_hparams *h = &m->hp;
    const int E = h->n_embd, HC = h->hc, H = HC * E;
    if (T < 1 || T > c->p.max_batch || T > QW_MAX_BATCH) return -1;
    if (c->pos + T > c->p.max_ctx) return -2;
    if (c->ckpt) {
        if (T > QW_REC_T || c->ckpt_T) return -4;   // one forward of at most QW_REC_T tokens per checkpoint
        c->ckpt_T = T;
    }
    for (int t = 0; t < T; t++) {
        if (tokens[t] < 0 || tokens[t] >= h->n_vocab) return -3;
        c->tokens[c->pos + t] = tokens[t];
    }
    // embeddings -> hc identical streams
    for (int t = 0; t < T; t++) {
        const qw_mat *te = &m->tok_embd;
        qw_dequant_row(te->type, te->data + (size_t) tokens[t] * te->row_bytes, c->x + (size_t) t * E, E);
        for (int s = 0; s < HC; s++) memcpy(c->R + (size_t) t * H + s * E, c->x + (size_t) t * E, sizeof(float) * (size_t) E);
    }
    TAP("model.input_embed", -1, c->x, E, T);

    float inject[QW_MAX_BATCH * 4];
    for (int il = 0; il < h->n_layer; il++) {
        const qw_layer *L = &m->layers[il];
        if (il == h->ple_layer) PROF(P_PLE, ple(c, il, T));
        PROF(P_HCMIX, hc_mix(c, T, L->hc_attn_norm, &L->hc_attn_down, &L->hc_attn_up, c->x, inject));
        TAP("hc_mixed", il, c->x, E, T);
        if (h->recurrent[il]) PROF(P_DN, deltanet(c, il, T, c->x, c->o));
        else PROF(P_QSA, qsa(c, il, T, c->pos, c->x, c->o));
        PROF(P_HCCOMB, hc_combine(c, T, c->o, inject));
        PROF(P_HCMIX, hc_mix(c, T, L->hc_ffn_norm, &L->hc_ffn_down, &L->hc_ffn_up, c->x, inject));
        TAP("hc_mixed", il, c->x, E, T);
        PROF(P_MOE, moe(c, il, T, c->x, c->o));
        TAP("ffn_out", il, c->o, E, T);
        PROF(P_HCCOMB, hc_combine(c, T, c->o, inject));
        TAP("l_last", il, c->R, H, T);
    }
    memcpy(c->hout, c->R, sizeof(float) * (size_t) T * H);
    // head: final mixer (no inject) is the output norm
    PROF(P_HEAD, hc_mix(c, T, m->out_hc_norm, &m->out_hc_down, &m->out_hc_up, c->x, NULL));
    TAP("result_norm", -1, c->x, E, T);
    if (logits) {
        int n_out = 0;
        for (int t = 0; t < T; t++) {
            const int keep = want ? want[t] : t == T - 1;
            if (!keep) continue;
            if (n_out != t) memcpy(c->x + (size_t) n_out * E, c->x + (size_t) t * E, sizeof(float) * (size_t) E);
            n_out++;
        }
        PROF(P_HEAD, qw_matmul(&m->output, c->x, n_out, E, logits, h->n_vocab, c->qscratch));
        TAP("result_output", -1, logits, h->n_vocab, n_out);
    }
    c->pos += T;
    c->st.tokens += (uint64_t) T;
    return 0;
}

// ---------------------------------------------------------------- speculative decoding

const float *qw_ctx_hidden(const qw_ctx *c) { return c->hout; }

void qw_ctx_checkpoint(qw_ctx *c) {
    const qw_hparams *h = &c->m->hp;
    QW_ASSERT(c->p.spec && !c->ckpt);
    const int conv_ch = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner;
    for (int il = 0; il < h->n_layer; il++)
        if (h->recurrent[il]) memcpy(c->dn[il].conv_bak, c->dn[il].conv, sizeof(float) * (size_t) (h->ssm_conv - 1) * conv_ch);
    memcpy(c->rec.ple_bak, c->ple_hist, sizeof(float) * (size_t) (h->ple_conv - 1) * h->ple_ngram * h->hc * h->n_embd);
    c->ckpt = 1;
    c->ckpt_pos = c->pos;
    c->ckpt_T = 0;
}

typedef struct { qw_ctx *c; int il, n; } replay_job;
static void replay_task(void *ctx, int hv, int thread) {
    const replay_job *r = ctx;
    const qw_hparams *h = &r->c->m->hp;
    const int S = h->ssm_state, NV = h->ssm_vheads, NK = h->ssm_groups, conv_ch = 2 * NK * S + h->ssm_inner;
    const size_t rec0 = (size_t) r->il * QW_REC_T;
    const float *bg = r->c->rec.bg + rec0 * 2 * NV;
    dn_job j = { r->c, r->il, r->n, r->c->rec.qkv + rec0 * conv_ch, bg, bg + NV, NULL, r->c->dn[r->il].S, r->c->dn[r->il].S, 2 * NV };
    dn_head_task(&j, hv, thread);
}

// Keep the first n_keep tokens of the checkpointed forward. All kept: bank S2 becomes current.
// Otherwise bank S (untouched) replays the kept tokens' recorded updates with the same arithmetic,
// so the state is bit-identical to running only those tokens.
void qw_ctx_commit(qw_ctx *c, int n_keep) {
    const qw_hparams *h = &c->m->hp;
    QW_ASSERT(c->ckpt && n_keep >= 0 && n_keep <= c->ckpt_T);
    if (c->m->experts) qw_experts_commit(c->m->experts, n_keep);
    const int conv_ch = 2 * h->ssm_groups * h->ssm_state + h->ssm_inner, KC = h->ssm_conv, H = h->hc * h->n_embd;
    c->ckpt = 0;
    if (n_keep == c->ckpt_T) {
        for (int il = 0; il < h->n_layer; il++)
            if (h->recurrent[il]) { float *t = c->dn[il].S; c->dn[il].S = c->dn[il].S2; c->dn[il].S2 = t; }
        return;
    }
    for (int il = 0; il < h->n_layer; il++) {
        if (!h->recurrent[il]) continue;
        float *st = c->dn[il].conv;
        memcpy(st, c->dn[il].conv_bak, sizeof(float) * (size_t) (KC - 1) * conv_ch);
        for (int t = 0; t < n_keep; t++) {
            memmove(st, st + conv_ch, sizeof(float) * (size_t) (KC - 2) * conv_ch);
            memcpy(st + (size_t) (KC - 2) * conv_ch, c->rec.raw + ((size_t) il * QW_REC_T + t) * conv_ch, sizeof(float) * (size_t) conv_ch);
        }
        if (n_keep) {
            replay_job r = { c, il, n_keep };
            qw_pool_run(replay_task, &r, h->ssm_vheads);
        }
    }
    const int hist = (h->ple_conv - 1) * h->ple_ngram;
    memcpy(c->ple_hist, c->rec.ple_bak, sizeof(float) * (size_t) hist * H);
    for (int t = 0; t < n_keep; t++) {
        memmove(c->ple_hist, c->ple_hist + H, sizeof(float) * (size_t) (hist - 1) * H);
        memcpy(c->ple_hist + (size_t) (hist - 1) * H, c->rec.ple_nrm + (size_t) t * H, sizeof(float) * (size_t) H);
    }
    c->pos = c->ckpt_pos + n_keep;
}

// MTP block (layer n_layer) at positions pos0..pos0+T-1: token t pairs the trunk's final residual
// h[t] at that position with the token that follows it. h_out receives the block's residual (the h of
// the next draft step) and logits the next-next-token logits of the tokens flagged in want (last if NULL).
int qw_mtp_forward(qw_ctx *c, const float *h_in, const int32_t *tokens, int T, int pos0, float *logits,
                   const uint8_t *want, float *h_out) {
    const qw_model *m = c->m;
    const qw_hparams *h = &m->hp;
    const int il = h->n_layer, E = h->n_embd, HC = h->hc, H = HC * E;
    const qw_layer *L = &m->layers[il];
    if (!c->p.spec || T < 1 || T > c->p.max_batch || pos0 + T > c->p.max_ctx) return -1;
    // [enorm(emb(tok)) ; hnorm(h)_s] per stream -> eh_proj -> R[t][s]
    for (int t = 0; t < T; t++) {
        const qw_mat *te = &m->tok_embd;
        float e[4096], hn[4 * 4096];
        qw_dequant_row(te->type, te->data + (size_t) tokens[t] * te->row_bytes, e, E);
        rms_norm(e, L->mtp_enorm, e, E, h->eps);
        rms_norm(h_in + (size_t) t * H, L->mtp_hnorm, hn, H, h->eps);   // one RMS over all hc*E values
        for (int s = 0; s < HC; s++) {
            float *row = c->mtp_in + ((size_t) t * HC + s) * 2 * E;
            memcpy(row, e, sizeof(float) * (size_t) E);
            memcpy(row + E, hn + (size_t) s * E, sizeof(float) * (size_t) E);
        }
    }
    qw_matmul(&L->eh_proj, c->mtp_in, T * HC, 2 * E, c->R, E, c->qscratch);
    float inject[QW_MAX_BATCH * 4];
    hc_mix(c, T, L->hc_attn_norm, &L->hc_attn_down, &L->hc_attn_up, c->x, inject);
    qsa(c, il, T, pos0, c->x, c->o);
    hc_combine(c, T, c->o, inject);
    hc_mix(c, T, L->hc_ffn_norm, &L->hc_ffn_down, &L->hc_ffn_up, c->x, inject);
    moe(c, il, T, c->x, c->o);
    hc_combine(c, T, c->o, inject);
    if (h_out) memcpy(h_out, c->R, sizeof(float) * (size_t) T * H);
    if (logits) {
        hc_mix(c, T, L->mtp_head_norm, &L->mtp_head_down, &L->mtp_head_up, c->x, NULL);
        int n_out = 0;
        for (int t = 0; t < T; t++) {
            if (!(want ? want[t] : t == T - 1)) continue;
            if (n_out != t) memcpy(c->x + (size_t) n_out * E, c->x + (size_t) t * E, sizeof(float) * (size_t) E);
            n_out++;
        }
        // the draft only proposes (the verify pass uses the exact output matrix), so a 4-bit copy will do
        const qw_mat *out = m->output_draft.data ? &m->output_draft : &m->output;
        PROF(P_HEAD, qw_matmul(out, c->x, n_out, E, logits, h->n_vocab, c->qscratch));
    }
    return 0;
}

// ---------------------------------------------------------------- debug: run one block on given inputs
// kind 0: attention block (DeltaNet or QSA, whichever layer il is), 1: MoE block. Uses positions 0..T-1.
int qw_debug_block(qw_ctx *c, int il, int kind, int T, const float *x, float *o) {
    if (T < 1 || T > c->p.max_batch) return -1;
    if (kind == 0) {
        if (c->m->hp.recurrent[il]) deltanet(c, il, T, x, o); else qsa(c, il, T, 0, x, o);
    } else {
        moe(c, il, T, x, o);
    }
    return 0;
}

// Debug: the hyper-connection steps of layer il. R_in [T][hc*E] is the residual entering the layer;
// attn_o and ffn_o are the block outputs to combine. Writes both mixer outputs and the residual after.
int qw_debug_hc(qw_ctx *c, int il, int T, const float *R_in, const float *attn_o, const float *ffn_o,
                float *x1, float *x2, float *R_out) {
    const qw_layer *L = &c->m->layers[il];
    const int E = c->m->hp.n_embd, H = c->m->hp.hc * E;
    float inject[QW_MAX_BATCH * 4];
    memcpy(c->R, R_in, sizeof(float) * (size_t) T * H);
    hc_mix(c, T, L->hc_attn_norm, &L->hc_attn_down, &L->hc_attn_up, c->x, inject);
    memcpy(x1, c->x, sizeof(float) * (size_t) T * E);
    hc_combine(c, T, attn_o, inject);
    hc_mix(c, T, L->hc_ffn_norm, &L->hc_ffn_down, &L->hc_ffn_up, c->x, inject);
    memcpy(x2, c->x, sizeof(float) * (size_t) T * E);
    hc_combine(c, T, ffn_o, inject);
    memcpy(R_out, c->R, sizeof(float) * (size_t) T * H);
    return 0;
}
