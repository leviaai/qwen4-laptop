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
} dn_state;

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
    int32_t *sel;                 // [max_ctx] selected cells for one token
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
    int prefetch;                 // predict and start reading the next layer's experts
};

static size_t max_qrow;   // bytes of the largest quantized activation row

// ---------------------------------------------------------------- small math helpers

static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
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
enum { P_PLE, P_HCMIX, P_HCCOMB, P_DN, P_DN_IN, P_DN_CONV, P_DN_CORE, P_DN_OUT, P_QSA, P_MOE, P_MOE_ROUTE, P_MOE_SHEXP,
       P_MOE_GU, P_MOE_ACT, P_MOE_DOWN, P_MOE_SUM, P_HEAD, P_QUANT, P_NPROF };
static const char *prof_name[P_NPROF] = { "ple (n-gram)", "hc mixer", "hc combine", "deltanet", "  dn in-proj", "  dn conv+norm",
    "  dn recurrence", "  dn gate+out-proj", "sparse attention", "moe", "  router", "  shared expert", "  experts gate/up",
    "  swiglu+quant", "  experts down", "  weighted sum", "head (logits)", "act quantize (all matmuls)" };
static double prof_t[P_NPROF];
#define PROF(i, stmt) do { const double _t0 = qw_time(); stmt; prof_t[i] += qw_time() - _t0; } while (0)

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
    const qw_dot_fn dot = qw_k.dot[j->W->type];
    const int n = j->W->cols;
    for (int r = r0; r < r1; r++) {
        const uint8_t *w = j->W->data + (size_t) r * j->W->row_bytes;
        for (int t = 0; t < j->T; t++) j->Y[(size_t) t * j->ldy + r] = dot(n, w, j->xq + (size_t) t * j->qrow);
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

#define MATMUL(W, X, T, ldx, Y, ldy) qw_matmul(&(W), X, T, ldx, Y, ldy, c->qscratch)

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
        } else if (il < h->n_layer) {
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
    c->sel = qw_alloc(sizeof(int32_t) * (size_t) p.max_ctx);
    max_qrow = (size_t) H * 4;
    c->qscratch = qw_alloc((size_t) B * max_qrow);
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
    return c;
}

void qw_ctx_free(qw_ctx *c) {
    if (!c) return;
    const qw_hparams *h = &c->m->hp;
    for (int il = 0; il < h->n_layer_all; il++) {
        qw_free(c->dn[il].conv); qw_free(c->dn[il].S);
        qw_free(c->at[il].K); qw_free(c->at[il].V); qw_free(c->at[il].kraw); qw_free(c->at[il].kpool);
    }
    void *bufs[] = { c->tokens, c->ple_hist, c->R, c->x, c->o, c->xn, c->g, c->lo, c->big, c->big2, c->small,
                     c->attn_out, c->scores, c->idx_scores, c->sel, c->qscratch, c->logits_tmp, c->moe_h, c->moe_g,
                     c->moe_out, c->moe_q, c->moe_ids, c->moe_w, c->ple_emb, c->ple_rows };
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
}

int qw_ctx_pos(const qw_ctx *c) { return c->pos; }
void qw_ctx_set_tap(qw_ctx *c, qw_tap_fn fn, void *ud) { c->tap = fn; c->tap_ud = ud; }
void qw_ctx_set_prefetch(qw_ctx *c, int on) { c->prefetch = on; }
void qw_ctx_set_route_tap(qw_ctx *c, qw_route_fn fn, void *ud) { c->route_tap = fn; c->route_ud = ud; }
qw_stats *qw_ctx_stats(qw_ctx *c) { return &c->st; }

#define TAP(name, layer, data, per, n) do { if (c->tap) c->tap(c->tap_ud, name, layer, data, per, n); } while (0)

// ---------------------------------------------------------------- hyper-connection mixer

// R [T][hc*E] -> x [T][E]; inject [T][hc] if the mixer has inject rows
static void hc_mix(qw_ctx *c, int T, const float *norm_w, const qw_mat *down, const qw_mat *up, float *x, float *inject) {
    const qw_hparams *h = &c->m->hp;
    const int E = h->n_embd, HC = h->hc, H = HC * E, LR = h->hc_lr;
    for (int t = 0; t < T; t++)
        for (int s = 0; s < HC; s++)
            rms_norm(c->R + (size_t) t * H + s * E, norm_w + s * E, c->xn + (size_t) t * H + s * E, E, h->eps);
    const int nlo = down->rows;   // LR + HC with inject, LR without
    qw_matmul(down, c->xn, T, H, c->lo, nlo, c->qscratch);
    const float inv = 1.0f / (float) HC;
    for (int t = 0; t < T; t++) {
        float *l = c->lo + (size_t) t * nlo;
        for (int i = 0; i < nlo; i++) l[i] *= inv;
        if (inject) for (int s = 0; s < HC; s++) inject[t * HC + s] = l[LR + s];
        qw_vec_silu(LR, l, l);
    }
    // gate = up . silu(lo); up takes the first LR entries of each lo row
    qw_matmul(up, c->lo, T, nlo, c->g, H, c->qscratch);
    for (int t = 0; t < T; t++) {
        const float *xn = c->xn + (size_t) t * H, *g = c->g + (size_t) t * H;
        float *o = x + (size_t) t * E;
        for (int i = 0; i < E; i++) {
            float acc = xn[i] * sigmoidf(g[i]);
            for (int s = 1; s < HC; s++) acc += xn[s * E + i] * sigmoidf(g[s * E + i]);
            o[i] = acc * inv;
        }
    }
}

// R_s += 2 sigmoid(inject_s) * o
static void hc_combine(qw_ctx *c, int T, const float *o, const float *inject) {
    const qw_hparams *h = &c->m->hp;
    const int E = h->n_embd, HC = h->hc;
    for (int t = 0; t < T; t++)
        for (int s = 0; s < HC; s++) {
            const float w = 2.0f * sigmoidf(inject[t * HC + s]);
            float *r = c->R + (size_t) t * HC * E + s * E;
            const float *ot = o + (size_t) t * E;
            for (int i = 0; i < E; i++) r[i] += ot[i] * w;
        }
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
    MATMUL(L->ple_key, c->ple_emb, T, E, key, H);
    MATMUL(L->ple_value, c->ple_emb, T, E, value, E);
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
    float *out;          // [T][vheads*state]
} dn_job;

static void dn_head_task(void *ctx, int hv, int thread) {
    const dn_job *j = ctx;
    const qw_hparams *h = &j->c->m->hp;
    const int S = h->ssm_state, NV = h->ssm_vheads, NK = h->ssm_groups;
    const int conv_ch = 2 * NK * S + h->ssm_inner;
    float *M = j->c->dn[j->il].S + (size_t) hv * S * S;
    const int hk = hv % NK;
    const float scale = 1.0f / sqrtf((float) S);
    float delta[256];
    for (int t = 0; t < j->T; t++) {
        const float *q = j->qkv + (size_t) t * conv_ch + hk * S;
        const float *k = j->qkv + (size_t) t * conv_ch + NK * S + hk * S;
        const float *v = j->qkv + (size_t) t * conv_ch + 2 * NK * S + hv * S;
        const float beta = j->beta[t * NV + hv], decay = j->gexp[t * NV + hv];
        for (int i = 0; i < S * S; i++) M[i] *= decay;
        // same operations as ggml's gated_delta_net: f32 dots, then fused multiply-add updates
        const qw_dot_fn dot = qw_k.dot[QW_F32];
        for (int r = 0; r < S; r++) delta[r] = (v[r] - dot(S, M + (size_t) r * S, k)) * beta;
        float *out = j->out + (size_t) t * NV * S + hv * S;
        for (int r = 0; r < S; r++) {
            float *row = M + (size_t) r * S;
            const float d = delta[r];
            for (int i = 0; i < S; i++) row[i] = fmaf(k[i], d, row[i]);
        }
        for (int r = 0; r < S; r++) out[r] = dot(S, M + (size_t) r * S, q) * scale;
    }
}

static void deltanet(qw_ctx *c, int il, int T, const float *x, float *o) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int E = h->n_embd, S = h->ssm_state, NV = h->ssm_vheads, NK = h->ssm_groups;
    const int conv_ch = 2 * NK * S + h->ssm_inner, KC = h->ssm_conv;
    const int ldz = conv_ch + h->ssm_inner;
    float *qkvz = c->big;                 // [T][conv_ch + inner]
    PROF(P_DN_IN, MATMUL(L->qkv_gate, x, T, E, qkvz, ldz));
    float *ba = c->small;                 // [T][2*NV]
    MATMUL(L->beta_alpha, x, T, E, ba, 2 * NV);

    double t0 = qw_time();
    TAP("linear_attn_qkvz", il, qkvz, ldz, T);
    // conv + silu, in place in the qkv part; the conv state keeps the last KC-1 raw inputs
    float *st = c->dn[il].conv;
    float raw[16];
    for (int t = 0; t < T; t++) {
        float *row = qkvz + (size_t) t * ldz;
        for (int ch = 0; ch < conv_ch; ch++) {
            const float *w = L->conv1d + (size_t) ch * KC;
            const float cur = row[ch];
            float acc = 0;
            for (int k = 0; k < KC - 1; k++) { raw[k] = st[(size_t) k * conv_ch + ch]; acc += w[k] * raw[k]; }
            acc += w[KC - 1] * cur;
            for (int k = 0; k < KC - 2; k++) st[(size_t) k * conv_ch + ch] = raw[k + 1];
            st[(size_t) (KC - 2) * conv_ch + ch] = cur;
            row[ch] = acc;
        }
    }
    // compact the qkv rows (stride ldz) into big2 [T][conv_ch] for the head tasks
    float *qkv = c->big2;
    for (int t = 0; t < T; t++) memcpy(qkv + (size_t) t * conv_ch, qkvz + (size_t) t * ldz, sizeof(float) * (size_t) conv_ch);
    TAP("conv_output_raw", il, qkv, conv_ch, T);
    for (int t = 0; t < T; t++) qw_vec_silu(conv_ch, qkv + (size_t) t * conv_ch, qkv + (size_t) t * conv_ch);
    TAP("conv_output_silu", il, qkv, conv_ch, T);
    for (int t = 0; t < T; t++) {
        float *row = qkv + (size_t) t * conv_ch;
        // L2-normalize q and k per head: rms_norm(eps/S) / sqrt(S)
        for (int hh = 0; hh < 2 * NK; hh++) {
            float *v = row + hh * S;
            rms_norm(v, NULL, v, S, h->eps / (float) S);
            const float r = 1.0f / sqrtf((float) S);
            for (int i = 0; i < S; i++) v[i] *= r;
        }
    }
    // beta = sigmoid, decay = exp(softplus(alpha + dt_bias) * a)
    float *beta = c->lo, *gexp = c->lo + T * NV;   // lo has room: B*(LR+HC) >= 2*B*NV
    for (int t = 0; t < T; t++)
        for (int v = 0; v < NV; v++) {
            beta[t * NV + v] = sigmoidf(ba[t * 2 * NV + v]);
            gexp[t * NV + v] = expf(softplusf(ba[t * 2 * NV + NV + v] + L->dt_bias[v]) * L->ssm_a[v]);
        }
    TAP("beta_sigmoid", il, beta, NV, T);
    float *core = c->g;                    // [T][NV*S]
    dn_job j = { c, il, T, qkv, beta, gexp, core };
    PROF(P_DN_CORE, qw_pool_run(dn_head_task, &j, NV));
    c->st.t_deltanet += qw_time() - t0;
    TAP("attn_output", il, core, NV * S, T);

    // gated norm: rms(out_h) * w * sigmoid(z_h)
    for (int t = 0; t < T; t++)
        for (int v = 0; v < NV; v++) {
            float *oh = core + (size_t) t * NV * S + v * S;
            const float *z = qkvz + (size_t) t * ldz + conv_ch + v * S;
            rms_norm(oh, L->ssm_norm, oh, S, h->eps);
            for (int i = 0; i < S; i++) oh[i] *= sigmoidf(z[i]);
        }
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

typedef struct { at_job *j; int t; int n_sel; const int32_t *sel; } at_tok;

static void at_head_task(void *ctx, int task, int thread) {
    at_tok *a = ctx;
    const at_job *j = a->j;
    qw_ctx *c = j->c;
    const qw_hparams *h = &c->m->hp;
    const int D = h->head_dim, NKV = h->n_head_kv, group = h->n_head / NKV;
    const int hq = task, hk = hq / group;
    const float *q = j->q + ((size_t) a->t * h->n_head + hq) * D;
    const qw_f16 *K = c->at[j->il].K, *V = c->at[j->il].V;
    float *sc = c->scores + (size_t) thread * c->p.max_ctx;
    const float scale = 1.0f / sqrtf((float) D);
    float mx = -INFINITY;
    // llama.cpp's CPU flash attention converts Q to f16 before the dot products
    float qh[512];
    for (int i = 0; i < D; i++) qh[i] = qw_f16_to_f32(qw_f32_to_f16(q[i]));
    for (int n = 0; n < a->n_sel; n++) {
        const qw_f16 *k = K + ((size_t) a->sel[n] * NKV + hk) * D;
        float d = 0;
        for (int i = 0; i < D; i++) d += qh[i] * qw_f16_to_f32(k[i]);
        sc[n] = d * scale;
        if (sc[n] > mx) mx = sc[n];
    }
    float sum = 0;
    for (int n = 0; n < a->n_sel; n++) { sc[n] = expf(sc[n] - mx); sum += sc[n]; }
    float acc[512] = {0};
    for (int n = 0; n < a->n_sel; n++) {
        const qw_f16 *v = V + ((size_t) a->sel[n] * NKV + hk) * D;
        const float pw = sc[n];
        for (int i = 0; i < D; i++) acc[i] += pw * qw_f16_to_f32(v[i]);
    }
    float *out = j->out + ((size_t) a->t * h->n_head + hq) * D;
    const float inv = 1.0f / sum;
    for (int i = 0; i < D; i++) out[i] = acc[i] * inv;
}

static void qsa(qw_ctx *c, int il, int T, const float *x, float *o) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    attn_state *A = &c->at[il];
    const int E = h->n_embd, D = h->head_dim, NH = h->n_head, NKV = h->n_head_kv, ID = h->idx_dim, KP = h->kpool;
    float *qg = c->big;                                 // [T][2*NH*D]
    float *kv = c->big2;                                // [T][2*NKV*D]: k then v
    MATMUL(L->wq, x, T, E, qg, 2 * NH * D);
    MATMUL(L->wk, x, T, E, kv, 2 * NKV * D);
    MATMUL(L->wv, x, T, E, kv + NKV * D, 2 * NKV * D);
    float *idxq = c->g;                                 // [T][idx_heads*ID]
    float *idxk = c->xn;                                // [T][ID]
    MATMUL(L->idx_q, x, T, E, idxq, h->idx_heads * ID);
    MATMUL(L->idx_k, x, T, E, idxk, ID);

    double t0 = qw_time();
    float *q = c->attn_out;                             // [T][NH*D] attention output
    float *qn = c->xn + (size_t) T * ID;                // [T][NH][D] normed, roped queries (after idxk)
    for (int t = 0; t < T; t++) {
        const int p = c->pos + t;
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
    // attention, token by token (the selection differs per token)
    at_job j = { c, il, T, qn, q };
    for (int t = 0; t < T; t++) {
        const int p = c->pos + t;
        const int n_sel = qsa_select(c, il, p, idxq + (size_t) t * h->idx_heads * ID, c->sel);
        at_tok a = { &j, t, n_sel, c->sel };
        qw_pool_run(at_head_task, &a, NH);
    }
    // gate with sigmoid(gate) and project
    for (int t = 0; t < T; t++)
        for (int hh = 0; hh < NH; hh++) {
            float *out = q + ((size_t) t * NH + hh) * D;
            const float *gate = qg + (size_t) t * 2 * NH * D + hh * 2 * D + D;
            for (int i = 0; i < D; i++) out[i] *= sigmoidf(gate[i]);
        }
    c->st.t_attn += qw_time() - t0;
    MATMUL(L->wo, q, T, NH * D, o, E);
    TAP("attn_output", il, o, E, T);
}

// ---------------------------------------------------------------- MoE

typedef struct {
    qw_ctx *c;
    int il;
    int n_assign;                 // T * n_used
    const uint8_t *blob[64 * 8];  // per assignment
    const uint8_t *xq;            // quantized inputs per token [T][qrow]
    size_t qrow;
    int chunk;
    int phase;                    // 0 gate/up, 1 down
    size_t hq_row;                // quantized h row bytes
    int list[64 * 8];             // assignments computed in this wave
    int n_list;
} moe_job;

static void moe_task(void *ctx, int task, int thread) {
    moe_job *j = ctx;
    qw_ctx *c = j->c;
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[j->il];
    const int U = h->n_expert_used, F = h->n_ff_exp, E = h->n_embd;
    const int rows = j->phase == 0 ? F : E;
    const int n_chunks = (rows + j->chunk - 1) / j->chunk;
    const int a = j->list[task / n_chunks], ck = task % n_chunks;
    const int r0 = ck * j->chunk, r1 = QW_MIN(rows, r0 + j->chunk);
    const uint8_t *blob = j->blob[a];
    const int t = a / U;
    if (j->phase == 0) {
        const qw_dot_fn dg = qw_k.dot[L->ex_gate.type], du = qw_k.dot[L->ex_up.type];
        const uint8_t *xq = j->xq + (size_t) t * j->qrow;
        for (int r = r0; r < r1; r++) {
            c->moe_g[(size_t) a * F + r] = dg(E, blob + L->ex_gate.offset + (size_t) r * L->ex_gate.row_bytes, xq);
            c->moe_h[(size_t) a * F + r] = du(E, blob + L->ex_up.offset + (size_t) r * L->ex_up.row_bytes, xq);
        }
    } else {
        const qw_dot_fn dd = qw_k.dot[L->ex_down.type];
        const uint8_t *hq = c->moe_q + (size_t) a * j->hq_row;
        for (int r = r0; r < r1; r++)
            c->moe_out[(size_t) a * E + r] = dd(F, blob + L->ex_down.offset + (size_t) r * L->ex_down.row_bytes, hq);
    }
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
// reading them. A wrong guess costs one wasted read; the real choices are still requested on demand.
static void prefetch_next(qw_ctx *c, int il, int T, const float *x) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int NE = h->n_expert, U = h->n_expert_used, E = h->n_embd;
    float *logits = c->small + (size_t) T * NE;   // past route()'s logits
    if ((size_t) 2 * T * NE > (size_t) c->p.max_batch * 512) T = c->p.max_batch * 512 / (2 * NE);
    MATMUL(L->router, x, T, E, logits, NE);
    int ids[64 * 8], n = 0;
    for (int t = 0; t < T; t++) {
        float *l = logits + (size_t) t * NE;
        for (int k = 0; k < U; k++) {
            int best = 0;
            for (int e = 1; e < NE; e++) if (l[e] > l[best]) best = e;
            l[best] = -INFINITY;
            int dup = 0;
            for (int q = 0; q < n; q++) dup |= ids[q] == best;
            if (!dup) ids[n++] = best;
        }
    }
    qw_experts_prefetch(c->m->experts, il, ids, n);
}

static void moe(qw_ctx *c, int il, int T, const float *x, float *o) {
    const qw_hparams *h = &c->m->hp;
    const qw_layer *L = &c->m->layers[il];
    const int U = h->n_expert_used, F = h->n_ff_exp, E = h->n_embd;
    PROF(P_MOE_ROUTE, route(c, il, T, x));
    if (c->route_tap) c->route_tap(c->route_ud, il, c->moe_ids, c->moe_w, U, T);

    double t0 = qw_time();
    // ask for all experts of all tokens at once (one I/O per missing blob)
    qw_experts_request(c->m->experts, il, c->moe_ids, T * U);
    if (c->prefetch && il + 1 < h->n_layer) prefetch_next(c, il + 1, T, x);

    // shared expert while the routed ones load
    float *sh_g = c->big, *sh_u = c->big + (size_t) T * h->n_ff_shexp;
    MATMUL(L->sh_gate, x, T, E, sh_g, h->n_ff_shexp);
    MATMUL(L->sh_up, x, T, E, sh_u, h->n_ff_shexp);
    for (int t = 0; t < T; t++) qw_vec_swiglu(h->n_ff_shexp, sh_g + (size_t) t * h->n_ff_shexp, sh_g + (size_t) t * h->n_ff_shexp, sh_u + (size_t) t * h->n_ff_shexp);
    TAP("ffn_swiglu", il, sh_g, h->n_ff_shexp, T);
    MATMUL(L->sh_down, sh_g, T, h->n_ff_shexp, o, E);
    TAP("ffn_shexp", il, o, E, T);
    for (int t = 0; t < T; t++) {
        const float sgate = sigmoidf(qw_k.dot[QW_F32](E, L->sh_gate_inp, x + (size_t) t * E));
        for (int i = 0; i < E; i++) o[(size_t) t * E + i] *= sgate;
    }
    TAP("ffn_shexp_gated", il, o, E, T);

    static moe_job job;   // one context per process; too big for the stack
    moe_job *j = &job;
    memset(j, 0, sizeof *j);
    j->c = c; j->il = il; j->n_assign = T * U;
    QW_ASSERT(j->n_assign <= 64 * 8);

    // quantize token inputs for gate/up (all expert gate/up types take Q8_K)
    const int vt = qw_vec_dot_type(L->ex_gate.type);
    QW_ASSERT(vt == qw_vec_dot_type(L->ex_up.type));
    j->qrow = qw_row_bytes(vt, E);
    for (int t = 0; t < T; t++) qw_quantize_act(vt, x + (size_t) t * E, c->qscratch + (size_t) t * j->qrow, E);
    j->xq = c->qscratch;
    const int vd = qw_vec_dot_type(L->ex_down.type);
    j->hq_row = qw_row_bytes(vd, F);
    const int nth = qw_pool_size();

    // Compute in waves: every expert already in RAM runs at once; then whatever has arrived from the
    // SSD in the meantime, waiting only when nothing is ready. With mmap'd experts this is one wave.
    uint8_t done[64 * 8] = { 0 };
    int remaining = j->n_assign;
    while (remaining) {
        j->n_list = 0;
        for (int a = 0; a < j->n_assign; a++) {
            if (done[a]) continue;
            const uint8_t *b = qw_experts_try(c->m->experts, il, c->moe_ids[a]);
            if (b) { j->blob[a] = b; j->list[j->n_list++] = a; }
        }
        if (!j->n_list) {
            const double tw = qw_time();
            for (int a = 0; a < j->n_assign; a++)
                if (!done[a]) { j->blob[a] = qw_experts_get(c->m->experts, il, c->moe_ids[a]); j->list[j->n_list++] = a; break; }
            c->st.t_experts_wait += qw_time() - tw;
        }
        const int n = j->n_list;
        j->phase = 0;
        j->chunk = QW_MIN(F, QW_MAX(16, F * n / (nth * 4) + 1));
        PROF(P_MOE_GU, qw_pool_run(moe_task, j, n * ((F + j->chunk - 1) / j->chunk)));
        for (int i = 0; i < n; i++) {
            const int a = j->list[i];
            float *g = c->moe_g + (size_t) a * F;
            qw_vec_swiglu(F, g, g, c->moe_h + (size_t) a * F);
            qw_quantize_act(vd, g, c->moe_q + (size_t) a * j->hq_row, F);
        }
        j->phase = 1;
        j->chunk = QW_MIN(E, QW_MAX(32, E * n / (nth * 4) + 1));
        PROF(P_MOE_DOWN, qw_pool_run(moe_task, j, n * ((E + j->chunk - 1) / j->chunk)));
        for (int i = 0; i < n; i++) done[j->list[i]] = 1;
        remaining -= n;
    }
    TAP("ffn_moe_swiglu", il, c->moe_g, F * U, T);
    qw_experts_release(c->m->experts, il);
    TAP("ffn_moe_down", il, c->moe_out, E * U, T);

    // weighted sum in slot order, then add the shared expert (llama.cpp: moe_out + shexp)
    for (int t = 0; t < T; t++) {
        float *ot = o + (size_t) t * E;
        float acc[4096];
        for (int i = 0; i < E; i++) acc[i] = c->moe_out[(size_t) (t * U) * E + i] * c->moe_w[t * U];
        for (int k = 1; k < U; k++) {
            const float *eo = c->moe_out + (size_t) (t * U + k) * E;
            const float w = c->moe_w[t * U + k];
            for (int i = 0; i < E; i++) acc[i] += eo[i] * w;
        }
        for (int i = 0; i < E; i++) ot[i] = acc[i] + ot[i];
    }
    c->st.t_moe += qw_time() - t0;
}

// ---------------------------------------------------------------- forward

int qw_forward(qw_ctx *c, const int32_t *tokens, int T, float *logits, const uint8_t *want) {
    const qw_model *m = c->m;
    const qw_hparams *h = &m->hp;
    const int E = h->n_embd, HC = h->hc, H = HC * E;
    if (T < 1 || T > c->p.max_batch) return -1;
    if (c->pos + T > c->p.max_ctx) return -2;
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

    float inject[64 * 4];
    for (int il = 0; il < h->n_layer; il++) {
        const qw_layer *L = &m->layers[il];
        if (il == h->ple_layer) PROF(P_PLE, ple(c, il, T));
        PROF(P_HCMIX, hc_mix(c, T, L->hc_attn_norm, &L->hc_attn_down, &L->hc_attn_up, c->x, inject));
        TAP("hc_mixed", il, c->x, E, T);
        if (h->recurrent[il]) PROF(P_DN, deltanet(c, il, T, c->x, c->o));
        else PROF(P_QSA, qsa(c, il, T, c->x, c->o));
        PROF(P_HCCOMB, hc_combine(c, T, c->o, inject));
        PROF(P_HCMIX, hc_mix(c, T, L->hc_ffn_norm, &L->hc_ffn_down, &L->hc_ffn_up, c->x, inject));
        TAP("hc_mixed", il, c->x, E, T);
        PROF(P_MOE, moe(c, il, T, c->x, c->o));
        TAP("ffn_out", il, c->o, E, T);
        PROF(P_HCCOMB, hc_combine(c, T, c->o, inject));
        TAP("l_last", il, c->R, H, T);
    }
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

// ---------------------------------------------------------------- debug: run one block on given inputs
// kind 0: attention block (DeltaNet or QSA, whichever layer il is), 1: MoE block. Uses positions 0..T-1.
int qw_debug_block(qw_ctx *c, int il, int kind, int T, const float *x, float *o) {
    if (T < 1 || T > c->p.max_batch) return -1;
    if (kind == 0) {
        if (c->m->hp.recurrent[il]) deltanet(c, il, T, x, o); else qsa(c, il, T, x, o);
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
    float inject[64 * 4];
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
