// Run single blocks of the engine on llama.cpp's own inputs and compare with llama.cpp's outputs,
// so each block's error is measured without error carried in from earlier layers.
//
//   build/test_blocks PACKED_DIR REF_PROMPT_DIR [first_layer last_layer]
//
// attention/DeltaNet block: input hc_mixed-L      -> compare attn_output-L / linear_attn_out-L
// MoE block:                input hc_mixed-L.1    -> compare ffn_out-L (and router top-8)
#include <math.h>
#include "../src/common.h"
#include "../src/cpu.h"
#include "../src/experts.h"
#include "../src/model.h"
#include "../src/ngram.h"
#include "../src/platform.h"

static float *load_ref(const char *dir, const char *name, size_t *n) {
    char p[1200];
    snprintf(p, sizeof p, "%s/tensors/%s.bin", dir, name);
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *d = malloc((size_t) sz);
    if (fread(d, 1, (size_t) sz, f) != (size_t) sz) { fclose(f); free(d); return NULL; }
    fclose(f);
    *n = (size_t) sz / 4;
    return d;
}

static double cos_min(const float *a, const float *b, int T, int n, int *worst, double *mean) {
    double mn = 2, sum = 0;
    for (int t = 0; t < T; t++) {
        double ab = 0, aa = 0, bb = 0;
        for (int i = 0; i < n; i++) {
            const double x = a[(size_t) t * n + i], y = b[(size_t) t * n + i];
            ab += x * y; aa += x * x; bb += y * y;
        }
        const double c = ab / (sqrt(aa * bb) + 1e-30);
        sum += c;
        if (c < mn) { mn = c; *worst = t; }
    }
    *mean = sum / T;
    return mn;
}

// positions whose output is not bit-identical, and the largest relative difference
static int n_inexact(const float *a, const float *b, int T, int n, double *maxrel) {
    int bad = 0;
    double mx = 0, scale = 0;
    for (size_t i = 0; i < (size_t) T * n; i++) scale = fmax(scale, fabs(b[i]));
    for (int t = 0; t < T; t++) {
        int d = 0;
        for (int i = 0; i < n; i++) {
            const double x = a[(size_t) t * n + i], y = b[(size_t) t * n + i];
            if (x != y) { d = 1; mx = fmax(mx, fabs(x - y) / (scale + 1e-30)); }
        }
        bad += d;
    }
    *maxrel = mx;
    return bad;
}

static struct { int32_t ids[64 * 8]; int T; } R;
static void route_tap(void *ud, int layer, const int32_t *ids, const float *w, int k, int n_tokens) {
    memcpy(R.ids, ids, sizeof(int32_t) * (size_t) (k * n_tokens));
    R.T = n_tokens;
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: test_blocks PACKED REF_PROMPT_DIR [l0 l1]\n"); return 1; }
    qw_cpu_check_or_die();
    qw_cpu_init_kernels(getenv("QW_SCALAR") != NULL);
    qw_model m;
    if (qw_model_load(&m, argv[1])) return 1;
    qw_pool_init(qw_cpu_physical_count());
    qw_experts_params xp = { 0, 0, 2, 1, 0 };
    qw_ngram_params np = { 0, 0 };
    m.experts = qw_experts_open(&m, xp);
    m.ngram = qw_ngram_open(&m, np);
    const char *ref = argv[2];
    const int l0 = argc > 3 ? atoi(argv[3]) : 0, l1 = argc > 4 ? atoi(argv[4]) : m.hp.n_layer - 1;
    const int E = m.hp.n_embd, U = m.hp.n_expert_used;
    int fails = 0;

    size_t n;
    float *tok = load_ref(ref, "model.input_embed", &n);
    if (!tok) QW_DIE("no reference in %s", ref);
    const int T = (int) (n / (size_t) E);
    if (T > 64) QW_DIE("prompt has %d tokens; this test handles at most 64", T);
    free(tok);
    qw_ctx_params cp = { 4096, 64, qw_pool_size(), 0 };
    float *o = malloc(sizeof(float) * (size_t) T * E);
    printf("%-5s %-10s %10s %10s %6s %s\n", "layer", "block", "min cos", "mean cos", "worst", "router sets equal");
    for (int il = l0; il <= l1; il++) {
        for (int kind = 0; kind < 2; kind++) {
            char in_name[64], out_name[64];
            if (kind == 0) {
                snprintf(in_name, sizeof in_name, "hc_mixed-%d", il);
                snprintf(out_name, sizeof out_name, "%s-%d", m.hp.recurrent[il] ? "linear_attn_out" : "attn_output", il);
            } else {
                snprintf(in_name, sizeof in_name, "hc_mixed-%d.1", il);
                snprintf(out_name, sizeof out_name, "ffn_out-%d", il);
            }
            size_t ni, no;
            float *x = load_ref(ref, in_name, &ni), *y = load_ref(ref, out_name, &no);
            if (!x || !y) { free(x); free(y); continue; }
            qw_ctx *c = qw_ctx_new(&m, cp);   // fresh state: positions 0..T-1
            qw_ctx_set_route_tap(c, route_tap, NULL);
            qw_debug_block(c, il, kind, T, x, o);
            int worst = 0;
            double mean;
            const double mn = cos_min(o, y, T, E, &worst, &mean);
            double mrel;
            const int bad = n_inexact(o, y, T, E, &mrel);
            if (mn < 0.99999) fails++;
            printf("%-5d %-10s %10.6f %10.6f %6d  inexact %2d/%d maxrel %.1e", il, kind ? "moe" : (m.hp.recurrent[il] ? "deltanet" : "qsa"), mn, mean, worst, bad, T, mrel);
            if (kind == 1) {
                char rn[64];
                snprintf(rn, sizeof rn, "ffn_moe_topk-%d", il);
                size_t nr;
                int32_t *rids = (int32_t *) load_ref(ref, rn, &nr);
                int same = 0;
                for (int t = 0; rids && t < T; t++) {
                    int ok = 1;
                    for (int a = 0; a < U; a++) {
                        int f = 0;
                        for (int b = 0; b < U; b++) f |= R.ids[t * U + a] == rids[t * U + b];
                        ok &= f;
                    }
                    same += ok;
                }
                printf("  %d/%d", same, T);
                if (same != T) fails++;
                free(rids);
            }
            printf("\n");
            qw_ctx_free(c);
            free(x); free(y);
        }
    }
    // hyper-connection steps, on the reference residual of the previous layer
    printf("\n%-5s %12s %12s %12s\n", "layer", "mix1 (attn)", "mix2 (ffn)", "residual");
    const int H = m.hp.hc * E;
    float *x1 = malloc(sizeof(float) * (size_t) T * E), *x2 = malloc(sizeof(float) * (size_t) T * E), *Ro = malloc(sizeof(float) * (size_t) T * H);
    for (int il = QW_MAX(l0, 1); il <= l1; il++) {
        char a[64], b[64], d[64], e1[64], e2[64], f[64];
        snprintf(a, 64, "l_last-%d", il - 1); snprintf(b, 64, "%s-%d", m.hp.recurrent[il] ? "linear_attn_out" : "attn_output", il);
        snprintf(d, 64, "ffn_out-%d", il); snprintf(e1, 64, "hc_mixed-%d", il); snprintf(e2, 64, "hc_mixed-%d.1", il); snprintf(f, 64, "l_last-%d", il);
        size_t k;
        float *Rin = load_ref(ref, a, &k), *ao = load_ref(ref, b, &k), *fo = load_ref(ref, d, &k), *r1 = load_ref(ref, e1, &k), *r2 = load_ref(ref, e2, &k), *rR = load_ref(ref, f, &k);
        if (!Rin || !ao || !fo || !r1 || !r2 || !rR) continue;
        if (il == m.hp.ple_layer) { printf("%-5d (n-gram layer: residual changes before the mixer, skipped)\n", il); continue; }
        qw_ctx *c = qw_ctx_new(&m, cp);
        qw_debug_hc(c, il, T, Rin, ao, fo, x1, x2, Ro);
        int w; double mean;
        double c1 = cos_min(x1, r1, T, E, &w, &mean), c2 = cos_min(x2, r2, T, E, &w, &mean), c3 = cos_min(Ro, rR, T, H, &w, &mean);
        double r1x, r2x, r3x;
        const int b1 = n_inexact(x1, r1, T, E, &r1x), b2 = n_inexact(x2, r2, T, E, &r2x), b3 = n_inexact(Ro, rR, T, H, &r3x);
        if (c1 < 0.99999 || c2 < 0.99999 || c3 < 0.99999) fails++;
        printf("%-5d %12.7f %12.7f %12.7f   inexact %d %d %d  maxrel %.1e %.1e %.1e\n", il, c1, c2, c3, b1, b2, b3, r1x, r2x, r3x);
        qw_ctx_free(c);
        free(Rin); free(ao); free(fo); free(r1); free(r2); free(rR);
    }
    free(o);
    printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
