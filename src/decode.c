// Token generation with optional MTP speculative decoding. See decode.h.
//
// MTP bookkeeping: the MTP block keeps its own KV cache, one entry per trunk position q, built from the
// pair (h_q, token q+1) where h_q is the trunk's final residual at q. An entry can only be written once
// the next token is known, so the newest rows wait in `pend` until then. Draft steps write entries from
// draft residuals; the next round overwrites them with the true ones before anything reads them.
#include <math.h>
#include "decode.h"
#include "kernels.h"
#include "platform.h"

#define MAXR 8   // QW_REC_T in model.c: tokens per checkpointed forward
_Static_assert(QW_MTP_MAX + 1 <= MAXR, "a verify pass must fit one checkpointed forward");

struct qw_dec {
    qw_ctx *c;
    qw_model *m;
    int K, K_alloc, nv, H;   // K drafts per pass now, at most K_alloc (the buffers were sized for it)
    float conf;
    float *L;            // [(K+1)][nv] verify logits; L[0] also holds the last fed position's logits
    float *dl;           // [nv] draft logits
    float *ph;           // [MAXR][H] pending rows: residuals whose MTP entry is not written yet
    int32_t ptok[MAXR];  // token following each pending row (the last is filled in when known)
    int n_pend, pend_pos0;
    float *hd[2];        // [MAXR][H] MTP residual outputs (draft chain)
    int has_x;           // x was emitted but is not in the context yet
    int32_t x;
    qw_dec_stats st;
};

qw_dec *qw_dec_new(qw_ctx *c, qw_model *m, int mtp_max, float mtp_conf, float *logits) {
    qw_dec *d = qw_alloc(sizeof *d);
    d->c = c; d->m = m;
    d->K = d->K_alloc = QW_MAX(0, QW_MIN(mtp_max, QW_MTP_MAX));
    d->conf = mtp_conf;
    d->nv = m->hp.n_vocab;
    d->H = m->hp.hc * m->hp.n_embd;
    d->L = logits;
    if (d->K) {
        d->dl = qw_alloc(sizeof(float) * (size_t) d->nv);
        d->ph = qw_alloc(sizeof(float) * (size_t) MAXR * d->H);
        d->hd[0] = qw_alloc(sizeof(float) * (size_t) MAXR * d->H);
        d->hd[1] = qw_alloc(sizeof(float) * (size_t) MAXR * d->H);
    }
    return d;
}

void qw_dec_free(qw_dec *d) {
    if (!d) return;
    qw_free(d->dl); qw_free(d->ph); qw_free(d->hd[0]); qw_free(d->hd[1]);
    qw_free(d);
}

void qw_dec_reset(qw_dec *d) { d->n_pend = 0; d->has_x = 0; }
const float *qw_dec_logits(const qw_dec *d) { return d->L; }
qw_dec_stats qw_dec_get_stats(const qw_dec *d) { return d->st; }
int qw_dec_mtp(const qw_dec *d) { return d ? d->K : 0; }
int qw_dec_set_mtp(qw_dec *d, int k) { d->K = QW_MAX(0, QW_MIN(k, d->K_alloc)); return d->K; }
void qw_dec_reset_stats(qw_dec *d) { memset(&d->st, 0, sizeof d->st); }

// remember rows [0, n) of the last forward's residuals at positions pos0.. as pending
static void set_pending(qw_dec *d, int first_row, int n, int pos0) {
    memcpy(d->ph, qw_ctx_hidden(d->c) + (size_t) first_row * d->H, sizeof(float) * (size_t) n * d->H);
    d->n_pend = n;
    d->pend_pos0 = pos0;
}

int qw_dec_feed(qw_dec *d, const int32_t *toks, int n, int batch) {
    batch = QW_MIN(batch, QW_MAX_BATCH);
    int32_t b[QW_MAX_BATCH];
    const int total = n + d->has_x;
    for (int i = 0; i < total;) {
        const int m = QW_MIN(batch, total - i);
        for (int t = 0; t < m; t++) b[t] = (i + t == 0 && d->has_x) ? d->x : toks[i + t - d->has_x];
        const int p = qw_ctx_pos(d->c);
        // only the last batch's logits are used: the others skip the output matrix (~0.5 GB read)
        int rc = qw_forward(d->c, b, m, i + m == total ? d->L : NULL, NULL);
        if (rc) return rc;
        if (d->K) {
            // the pending rows now know their next token; then every row of this batch but the last
            if (d->n_pend) {
                d->ptok[d->n_pend - 1] = b[0];
                if ((rc = qw_mtp_forward(d->c, d->ph, d->ptok, d->n_pend, d->pend_pos0, NULL, NULL, NULL))) return rc;
            }
            if (m > 1 && (rc = qw_mtp_forward(d->c, qw_ctx_hidden(d->c), b + 1, m - 1, p, NULL, NULL, NULL))) return rc;
            set_pending(d, m - 1, 1, p + m - 1);
        }
        i += m;
        // a long pasted text can take minutes: Ctrl-C stops between batches (a forward cannot stop midway)
        if (i < total && qw_interrupted()) { d->has_x = 0; return QW_DEC_INTERRUPTED; }
    }
    d->has_x = 0;
    return 0;
}

// the draft's guess and its probability; overwrites l with exp(l - max) (vector exp: a libm exp per
// vocabulary entry cost ~5 ms per draft with MinGW)
static float top1(float *l, int n, int32_t *arg) {
    int best = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[best]) best = i;
    const double sum = qw_k.softmax_exp(n, l, l, l[best]);
    *arg = best;
    return (float) (1.0 / sum);
}

int qw_dec_next(qw_dec *d, qw_sampler *s, int32_t *out, int max, int (*stop)(void *, int32_t), void *ud) {
    int n_out = 0;
    if (max < 1) return 0;
    if (!d->has_x) {
        // first token after a feed: sample from the fed logits
        const int32_t x = qw_sampler_sample(s, d->L);
        qw_sampler_accept(s, x);
        out[n_out++] = x;
        d->x = x; d->has_x = 1;
        if (d->K && d->n_pend) d->ptok[d->n_pend - 1] = x;
        d->st.emitted++;
        if ((stop && stop(ud, x)) || n_out == max) return n_out;
    }
    qw_ctx *c = d->c;
    const int P = qw_ctx_pos(c) - 1;   // last position in the context; x goes to P + 1
    int32_t v[MAXR];
    v[0] = d->x;
    int nd = 0;
    const int kmax = QW_MIN(d->K, max - n_out - 1);   // never draft past what the caller asked for
    double t0 = qw_time();
    if (d->K) {
        // draft: the pending rows (the last pairs h_P with x) give the first guess; each next guess feeds
        // the MTP block its own residual. Stop below the confidence threshold.
        float *hin = d->ph;
        int rows = d->n_pend, pos0 = d->pend_pos0, cur = 0;
        int32_t *rtok = d->ptok;
        int32_t onetok;
        while (1) {
            const int want_logits = nd < kmax;
            int rc = qw_mtp_forward(c, hin, rtok, rows, pos0, want_logits ? d->dl : NULL, NULL, d->hd[cur]);
            if (rc) return -1;
            if (!want_logits) break;
            int32_t g;
            const float p = top1(d->dl, d->nv, &g);
            if (p < d->conf) break;
            v[++nd] = g;
            // next step: one row, the MTP residual of the last row, paired with the guess
            hin = d->hd[cur] + (size_t) (rows - 1) * d->H;
            pos0 = pos0 + rows;
            rows = 1;
            onetok = g;
            rtok = &onetok;
            cur ^= 1;
        }
        d->n_pend = 0;
    }
    double t1 = qw_time();
    d->st.t_draft += t1 - t0;
    // verify x and the drafts in one forward
    uint8_t want[MAXR];
    memset(want, 1, sizeof want);
    if (nd) qw_ctx_checkpoint(c);
    if (qw_forward(c, v, nd + 1, d->L, want)) return -1;
    d->st.t_verify += qw_time() - t1;
    int i = 0;
    int32_t tok;
    for (;;) {
        tok = qw_sampler_sample(s, d->L + (size_t) i * d->nv);
        qw_sampler_accept(s, tok);
        out[n_out++] = tok;
        d->st.emitted++;
        if (i < nd && tok == v[i + 1] && !(stop && stop(ud, tok)) && n_out < max) { i++; continue; }
        break;
    }
    if (nd) qw_ctx_commit(c, i + 1);
    d->st.rounds++;
    d->st.drafted += (uint64_t) nd;
    d->st.accepted += (uint64_t) i;
    if (d->K) {
        set_pending(d, 0, i + 1, P + 1);
        for (int r = 0; r < i; r++) d->ptok[r] = v[r + 1];
        d->ptok[i] = tok;
    }
    d->x = tok;
    d->has_x = 1;
    return n_out;
}
