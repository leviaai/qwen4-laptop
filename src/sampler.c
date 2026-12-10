// Sampling: greedy, temperature, top-k, top-p, min-p, repetition and presence penalties.
// All buffers are allocated once in qw_sampler_new.
#include <math.h>
#include "sampler.h"
#include "common.h"

struct qw_sampler {
    qw_sampler_params p;
    int n_vocab;
    int32_t *recent;
    int n_recent, recent_pos;
    int32_t *idx;
    float *prob;
    uint64_t rng;
};

qw_sampler *qw_sampler_new(qw_sampler_params p, int n_vocab) {
    qw_sampler *s = calloc(1, sizeof *s);
    s->p = p;
    s->n_vocab = n_vocab;
    if (s->p.repeat_last_n <= 0) s->p.repeat_last_n = 64;
    s->recent = calloc((size_t) s->p.repeat_last_n, sizeof(int32_t));
    s->idx = malloc(sizeof(int32_t) * (size_t) n_vocab);
    s->prob = malloc(sizeof(float) * (size_t) n_vocab);
    s->rng = p.seed ? p.seed : 0x853c49e6748fea9bull;
    return s;
}

void qw_sampler_free(qw_sampler *s) {
    if (!s) return;
    free(s->recent); free(s->idx); free(s->prob); free(s);
}

void qw_sampler_accept(qw_sampler *s, int32_t tok) {
    s->recent[s->recent_pos] = tok;
    s->recent_pos = (s->recent_pos + 1) % s->p.repeat_last_n;
    if (s->n_recent < s->p.repeat_last_n) s->n_recent++;
}

int32_t qw_argmax(const float *l, int n) {
    int best = 0;
    for (int i = 1; i < n; i++) if (l[i] > l[best]) best = i;
    return best;
}

static double rnd01(qw_sampler *s) {
    s->rng ^= s->rng << 13; s->rng ^= s->rng >> 7; s->rng ^= s->rng << 17;
    return (double) (s->rng >> 11) * (1.0 / 9007199254740992.0);
}

// token a ranks above token b: higher logit, then lower id (a total order, so ties come out the same
// way whatever the scan order)
static inline int above(const float *v, int32_t a, int32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); }

// restore the min-heap h[0..k) (root = lowest ranked) below position i
static void sift_down(int32_t *h, int k, int i, const float *v) {
    for (;;) {
        const int l = 2 * i + 1, r = l + 1;
        int m = i;
        if (l < k && above(v, h[m], h[l])) m = l;
        if (r < k && above(v, h[m], h[r])) m = r;
        if (m == i) return;
        const int32_t t = h[i]; h[i] = h[m]; h[m] = t;
        i = m;
    }
}

// the k highest-ranked tokens of v[0..n) into idx[0..k), best first. One pass over the vocabulary with a
// heap of k: O(n log k), where a selection sort makes k passes.
static void top_k_sort(int32_t *idx, const float *v, int n, int k) {
    for (int i = 0; i < k; i++) idx[i] = i;
    for (int i = k / 2 - 1; i >= 0; i--) sift_down(idx, k, i, v);
    for (int t = k; t < n; t++)
        if (above(v, t, idx[0])) { idx[0] = t; sift_down(idx, k, 0, v); }
    // heap sort: the lowest-ranked goes to the end each time, so the best ends up first
    for (int end = k - 1; end > 0; end--) {
        const int32_t t = idx[0]; idx[0] = idx[end]; idx[end] = t;
        sift_down(idx, end, 0, v);
    }
}

int32_t qw_sampler_sample(qw_sampler *s, float *logits) {
    const int n = s->n_vocab;
    // penalties over the recent window
    if (s->p.repeat_penalty != 1.0f || s->p.presence_penalty != 0.0f) {
        for (int i = 0; i < s->n_recent; i++) {
            int32_t t = s->recent[i];
            int seen = 0;
            for (int j = 0; j < i; j++) seen |= s->recent[j] == t;
            if (seen) continue;
            if (s->p.repeat_penalty != 1.0f) logits[t] = logits[t] > 0 ? logits[t] / s->p.repeat_penalty : logits[t] * s->p.repeat_penalty;
            logits[t] -= s->p.presence_penalty;
        }
    }
    if (s->p.temperature <= 0.0f) return qw_argmax(logits, n);

    // candidates: top_k (or all, capped at 1000 for speed: tokens beyond carry negligible mass)
    int k = s->p.top_k > 0 ? s->p.top_k : 1000;
    if (k > n) k = n;
    top_k_sort(s->idx, logits, n, k);
    const float mx = logits[s->idx[0]];
    double sum = 0;
    for (int i = 0; i < k; i++) { s->prob[i] = expf((logits[s->idx[i]] - mx) / s->p.temperature); sum += s->prob[i]; }
    for (int i = 0; i < k; i++) s->prob[i] = (float) (s->prob[i] / sum);
    // min-p
    if (s->p.min_p > 0) {
        const float floor = s->prob[0] * s->p.min_p;
        int keep = 1;
        while (keep < k && s->prob[keep] >= floor) keep++;
        k = keep;
    }
    // top-p
    if (s->p.top_p > 0 && s->p.top_p < 1.0f) {
        double c = 0;
        int keep = 0;
        while (keep < k) { c += s->prob[keep++]; if (c >= s->p.top_p) break; }
        k = keep;
    }
    double tot = 0;
    for (int i = 0; i < k; i++) tot += s->prob[i];
    double r = rnd01(s) * tot;
    for (int i = 0; i < k; i++) { r -= s->prob[i]; if (r <= 0) return s->idx[i]; }
    return s->idx[k - 1];
}
