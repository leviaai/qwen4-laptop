// Self-tuner: the thread-count measurement and tune.json. See tuner.h; the generation measurements
// (MTP, prefetch) need the loaded model and live in main.c.
#include "tuner.h"
#include "common.h"
#include "cpu.h"
#include "json.h"
#include "kernels.h"
#include "platform.h"
#include "quants.h"

#include <math.h>

// version 2: one MTP/prefetch result per model folder and budget, in "results"; version 1 had one, at the top level
#define TUNE_VERSION 2

void qw_tune_init(qw_tune *t) {
    memset(t, 0, sizeof *t);
}

int qw_tune_path(char *buf, size_t n) {
    char d[1000];
    if (!qw_cache_dir(d, sizeof d)) return 0;
    return snprintf(buf, n, "%s" QW_PATH_SEP "tune.json", d) < (int) n;
}

int qw_tune_budget_close(size_t a, size_t b) {
    if (!a || !b) return a == b;
    const double r = (double) a / (double) b;
    return r > 0.8 && r < 1.25;
}

const qw_tune_gen *qw_tune_find(const qw_tune *t, const char *model, size_t budget) {
    const qw_tune_gen *best = NULL;
    double best_d = 0;
    for (int i = 0; i < t->ngen; i++) {
        const qw_tune_gen *g = &t->gen[i];
        if (strcmp(g->model, model) || !qw_tune_budget_close(g->budget, budget)) continue;
        const double d = budget ? fabs(log((double) g->budget / (double) budget)) : 0;
        if (!best || d <= best_d) { best = g; best_d = d; }   // on a tie the newer one
    }
    return best;
}

void qw_tune_put(qw_tune *t, const qw_tune_gen *g) {
    int at = -1;
    for (int i = 0; i < t->ngen; i++)
        if (!strcmp(t->gen[i].model, g->model) && qw_tune_budget_close(t->gen[i].budget, g->budget)) at = i;
    if (at < 0 && t->ngen == QW_TUNE_MAX_GEN) at = 0;   // full: the oldest goes
    if (at >= 0) {   // the new result goes to the end (newest)
        memmove(&t->gen[at], &t->gen[at + 1], sizeof t->gen[0] * (size_t) (t->ngen - at - 1));
        t->ngen--;
    }
    t->gen[t->ngen++] = *g;
}

// one result from a JSON object; 0 if it is incomplete or out of range
static int gen_from_json(qw_tune_gen *g, const json *o) {
    const char *model = json_str(json_get(o, "model"), "");
    const int64_t budget = json_int(json_get(o, "budget"), -1);
    const int64_t k = json_int(json_get(o, "mtp_max"), -1), pf = json_int(json_get(o, "prefetch"), -1);
    if (!*model || strlen(model) >= sizeof g->model || budget < 0 || k < 0 || k > 6 || (pf != 0 && pf != 1)) return 0;
    memset(g, 0, sizeof *g);
    snprintf(g->model, sizeof g->model, "%s", model);
    g->budget = (size_t) budget;
    g->mtp_max = (int) k;
    g->prefetch = (int) pf;
    g->tok_s = json_num(json_get(o, "tok_s"), 0);
    return 1;
}

int qw_tune_load(qw_tune *t, const char *path) {
    qw_tune_init(t);
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    enum { CAP = 1 << 20 };   // QW_TUNE_MAX_GEN results with long, escaped paths stay well under this
    char *buf = malloc(CAP);
    if (!buf) { fclose(f); return -1; }
    const size_t n = fread(buf, 1, CAP - 1, f);
    fclose(f);
    buf[n] = 0;
    json *j = json_parse(buf, NULL, 0);
    free(buf);
    if (!j) return -1;
    int rc = -1;
    const int64_t v = json_int(json_get(j, "version"), 0);
    if (v == 1 || v == TUNE_VERSION) {
        snprintf(t->cpu, sizeof t->cpu, "%s", json_str(json_get(j, "cpu"), ""));
        t->threads = (int) json_int(json_get(j, "threads"), 0);
        t->thread_gbs = json_num(json_get(j, "thread_gbs"), 0);
        if (t->threads < 0 || t->threads > 1024) t->threads = 0;
        qw_tune_gen g;
        if (v == 1) {
            if (gen_from_json(&g, j)) qw_tune_put(t, &g);
        } else {
            const json *r = json_get(j, "results");
            for (int i = 0; r && i < json_len(r); i++)
                if (gen_from_json(&g, json_at(r, i))) qw_tune_put(t, &g);
        }
        rc = 0;
    }
    json_free(j);
    return rc;
}

static void put_str(FILE *f, const char *s) {
    fputc('"', f);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fprintf(f, "\\%c", *s);
        else if ((unsigned char) *s < 0x20) fprintf(f, "\\u%04x", (unsigned char) *s);
        else fputc(*s, f);
    }
    fputc('"', f);
}

int qw_tune_save(const qw_tune *t, const char *path) {
    char dir[1100];
    snprintf(dir, sizeof dir, "%s", path);
    char *cut = strrchr(dir, '/'), *cut2 = strrchr(dir, '\\');
    if (cut2 > cut) cut = cut2;
    if (cut) { *cut = 0; qw_mkdirs(dir); }
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    fprintf(f, "{\n  \"version\": %d,\n  \"cpu\": ", TUNE_VERSION);
    put_str(f, t->cpu);
    fprintf(f, ",\n  \"threads\": %d,\n  \"thread_gbs\": %.2f,\n  \"results\": [", t->threads, t->thread_gbs);
    for (int i = 0; i < t->ngen; i++) {
        const qw_tune_gen *g = &t->gen[i];
        fprintf(f, "%s\n    {\"model\": ", i ? "," : "");
        put_str(f, g->model);
        fprintf(f, ", \"budget\": %zu, \"mtp_max\": %d, \"prefetch\": %d, \"tok_s\": %.2f}", g->budget, g->mtp_max, g->prefetch, g->tok_s);
    }
    fprintf(f, "%s]\n}\n", t->ngen ? "\n  " : "");
    return fclose(f) ? -1 : 0;
}

// ---------------------------------------------------------------- threads

// A memory-bound workload shaped like generation: matrix-vector products of Q4_K weights (the experts'
// type) with a Q8_K activation, one pool job per matrix, so the time includes the workers' hand-offs
// between jobs. 40 matrices of 4096 x 2048 (190 MB): bigger than any CPU cache.
#define TM_COLS 2048
#define TM_ROWS 4096
#define TM_MATS 40
#define TM_RPT 64   // rows per task

typedef struct { const char *w; size_t rb; const void *x; float *y; } tm_job;

static void tm_task(void *ctx, int t, int thread) {
    (void) thread;
    const tm_job *j = ctx;
    const int r0 = t * TM_RPT;
    const char *w = j->w + (size_t) r0 * j->rb;
    if (qw_k.dot_rows[QW_Q4_K]) qw_k.dot_rows[QW_Q4_K](TM_COLS, w, j->rb, TM_RPT, j->x, j->y + r0);
    else for (int r = 0; r < TM_RPT; r++) j->y[r0 + r] = qw_k.dot[QW_Q4_K](TM_COLS, w + (size_t) r * j->rb, j->x);
}

static double tm_pass(char *w, size_t rb, const void *x, float *y) {
    const double t0 = qw_time();
    for (int m = 0; m < TM_MATS; m++) {
        tm_job j = { w + (size_t) m * TM_ROWS * rb, rb, x, y };
        qw_pool_run(tm_task, &j, TM_ROWS / TM_RPT);
    }
    return qw_time() - t0;
}

int qw_tune_threads(int verbose, double *gbs_out) {
    const size_t rb = qw_row_bytes(QW_Q4_K, TM_COLS), total = rb * TM_ROWS * TM_MATS;
    char *w = qw_alloc(total);
    // random quants; each block's two fp16 scales set to small normal numbers (random bits could be NaN)
    uint64_t r = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < total; i += 8) { r ^= r << 13; r ^= r >> 7; r ^= r << 17; memcpy(w + i, &r, QW_MIN((size_t) 8, total - i)); }
    const size_t bb = qw_type_bytes(QW_Q4_K);
    for (size_t b = 0; b + bb <= total; b += bb) {
        const qw_f16 s = qw_f32_to_f16(0.01f);
        memcpy(w + b, &s, 2);
        memcpy(w + b + 2, &s, 2);
    }
    float xf[TM_COLS];
    for (int i = 0; i < TM_COLS; i++) xf[i] = (float) ((i * 37) % 101) / 50.0f - 1.0f;
    void *x = qw_alloc(qw_row_bytes(QW_Q8_K, TM_COLS));
    qw_quantize_act(QW_Q8_K, xf, x, TM_COLS);
    float *y = qw_alloc(sizeof(float) * TM_ROWS);

    // candidates: all cores, all but one or two (the OS and the I/O threads need some), the performance
    // cores alone on a hybrid CPU, and powers of two in between
    const int phys = qw_cpu_physical_count(), perf = qw_cpu_perf_count();
    int cand[16], nc = 0;
    const int want[] = { phys, phys - 1, phys - 2, perf, 2, 4, 8, 16, 32, 64 };
    for (size_t i = 0; i < sizeof want / sizeof want[0]; i++) {
        const int c = want[i];
        if (c < 1 || c > phys || nc == 16) continue;
        int dup = 0;
        for (int k = 0; k < nc; k++) dup |= cand[k] == c;
        if (!dup) cand[nc++] = c;
    }
    for (int i = 1; i < nc; i++)   // ascending
        for (int k = i; k > 0 && cand[k - 1] > cand[k]; k--) { const int s = cand[k]; cand[k] = cand[k - 1]; cand[k - 1] = s; }

    double speed[16];
    int best = 0;
    for (int i = 0; i < nc; i++) {
        qw_pool_init(cand[i]);
        tm_pass(w, rb, x, y);   // warm up: threads started, pages touched
        double t = 1e30;
        const double until = qw_time() + 0.4;
        for (int rep = 0; rep < 50 && (rep < 3 || qw_time() < until); rep++) t = QW_MIN(t, tm_pass(w, rb, x, y));
        qw_pool_shutdown();
        speed[i] = total / t / 1e9;
        if (verbose) fprintf(stderr, "  %2d threads: %.1f GB/s%s\n", cand[i], speed[i], cand[i] == perf && perf < phys ? "  (performance cores)" : "");
        if (speed[i] > speed[best]) best = i;
    }
    int pick = best;
    for (int i = 0; i < nc; i++)
        if (speed[i] >= 0.97 * speed[best] && cand[i] < cand[pick]) pick = i;
    if (gbs_out) *gbs_out = speed[pick];
    qw_free(w);
    qw_free(x);
    qw_free(y);
    return cand[pick];
}
