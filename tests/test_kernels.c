// Kernel tests: every AVX2 kernel against its scalar twin, on random blocks.
//   quantizers: bit-exact
//   dot products: the integer parts are exact; float accumulation order differs, so we require
//   |avx2 - scalar| <= 1e-5 * sum(|w_i * x_i|)
#include <math.h>
#include <immintrin.h>
#include "../src/common.h"
#include "../src/cpu.h"
#include "../src/kernels.h"

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t) (rng >> 16); }
static float rndf(void) { return (rnd() % 20001) / 10000.0f - 1.0f; }

// random bytes with sane fp16 scale fields
static void random_blocks(int type, void *buf, int n) {
    size_t nb = qw_row_bytes(type, n);
    uint8_t *p = buf;
    for (size_t i = 0; i < nb; i++) p[i] = (uint8_t) rnd();
    int nblk = n / qw_type_block(type);
    for (int b = 0; b < nblk; b++) {
        uint8_t *blk = p + b * qw_type_bytes(type);
        qw_f16 d = qw_f32_to_f16(0.001f + 0.01f * (rnd() % 100) / 100.0f);
        qw_f16 dm = qw_f32_to_f16(0.001f + 0.01f * (rnd() % 100) / 100.0f);
        switch (type) {
            case QW_Q8_0: case QW_IQ4_NL: case QW_IQ4_XS: memcpy(blk, &d, 2); break;
            case QW_Q4_K: case QW_Q5_K: memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2); break;
            case QW_Q6_K: memcpy(blk + 208, &d, 2); break;
            case QW_Q8_0 + 100: break;
        }
        if (type == QW_Q8_0) for (int j = 2; j < 34; j++) if ((int8_t) blk[j] == -128) blk[j] = 0x81;
    }
    if (type == QW_F16) { qw_f16 *h = buf; for (int i = 0; i < n; i++) h[i] = qw_f32_to_f16(rndf()); }
    if (type == QW_BF16) { qw_bf16 *h = buf; for (int i = 0; i < n; i++) h[i] = qw_f32_to_bf16(rndf()); }
    if (type == QW_F32) { float *f = buf; for (int i = 0; i < n; i++) f[i] = rndf(); }
}

static int failures = 0;

static void test_dot(int type, int n) {
    qw_kernels sc, av;
    qw_kernels_init_scalar(&sc);
    qw_kernels_init_avx2(&av);
    void *w = malloc(qw_row_bytes(type, n));
    float *x = malloc(n * sizeof(float)), *wf = malloc(n * sizeof(float)), *xf = malloc(n * sizeof(float));
    const int vt = qw_vec_dot_type(type);
    void *xq = malloc(qw_row_bytes(vt, n) + 64);
    double worst = 0;
    for (int trial = 0; trial < 200; trial++) {
        random_blocks(type, w, n);
        for (int i = 0; i < n; i++) x[i] = rndf() * (trial % 3 == 0 ? 100.f : 1.f);
        qw_k = sc;
        qw_quantize_act(vt, x, xq, n);
        float a = sc.dot[type](n, w, xq);
        float b = av.dot[type](n, w, xq);
        // magnitude: sum |w_i x_i| from dequantized values
        qw_dequant_row(type, w, wf, n);
        if (vt == QW_Q8_K) {
            const block_q8_K *q = xq;
            for (int i = 0; i < n; i++) xf[i] = q[i / QK_K].d * q[i / QK_K].qs[i % QK_K];
        } else {
            qw_dequant_row(vt, xq, xf, n);
        }
        double mag = 0;
        for (int i = 0; i < n; i++) mag += fabs((double) wf[i] * xf[i]);
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double) wf[i] * xf[i];
        double err = fabs((double) a - b) / (mag + 1e-30);
        double err2 = fabs((double) a - ref) / (mag + 1e-30);   // scalar dot vs dequantized float dot
        if (err > worst) worst = err;
        if (err2 > worst) worst = err2;
    }
    int ok = worst <= 1e-5;
    printf("  dot %-7s n=%-5d worst rel err %.2e  %s\n", qw_type_name(type), n, worst, ok ? "ok" : "FAIL");
    failures += !ok;
    free(w); free(x); free(wf); free(xf); free(xq);
}

// multi-token dot: one weight row against 1-4 activation rows must equal single dots bit for bit
// (batched prefill and MTP verification rely on it)
static void test_dotn(int type, int n) {
    qw_kernels av;
    qw_kernels_init_avx2(&av);
    if (!av.dotn[type]) return;
    const int vt = qw_vec_dot_type(type);
    const size_t qb = qw_row_bytes(vt, n);
    void *w = malloc(qw_row_bytes(type, n));
    float *x = malloc(n * sizeof(float));
    uint8_t *xq = malloc(4 * qb + 64);
    int bad = 0;
    for (int trial = 0; trial < 100; trial++) {
        random_blocks(type, w, n);
        qw_k = av;
        const void *xs[4];
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < n; i++) x[i] = rndf() * (float) (1 + 30 * (trial % 3 == 0) * (k + 1));
            qw_quantize_act(vt, x, xq + k * qb, n);
            xs[k] = xq + k * qb;
        }
        for (int nx = 1; nx <= 4; nx++) {
            float out[4];
            av.dotn[type](n, w, xs, nx, out);
            for (int k = 0; k < nx; k++) { const float r = av.dot[type](n, w, xs[k]); bad += memcmp(&r, &out[k], 4) != 0; }
        }
    }
    printf("  dotn %-7s n=%-5d nx=1..4 vs dot  %s\n", qw_type_name(type), n, bad ? "NOT bit-identical" : "bit-identical  ok");
    failures += bad != 0;
    free(w); free(x); free(xq);
}

static void test_quant(int vt, int n) {
    qw_kernels sc, av;
    qw_kernels_init_scalar(&sc);
    qw_kernels_init_avx2(&av);
    float *x = malloc(n * sizeof(float));
    size_t nb = qw_row_bytes(vt, n);
    uint8_t *a = malloc(nb), *b = malloc(nb);
    int bad = 0;
    for (int trial = 0; trial < 500; trial++) {
        for (int i = 0; i < n; i++) x[i] = rndf() * (float) (1 + trial % 7) * (trial % 5 ? 1.f : 1000.f);
        if (trial % 11 == 0) for (int i = 0; i < n; i += 3) x[i] = (float) (int) (x[i] * 4) / 4.0f;   // ties
        qw_k = sc; qw_quantize_act(vt, x, a, n);
        qw_k = av; qw_quantize_act(vt, x, b, n);
        if (memcmp(a, b, nb)) bad++;
    }
    printf("  quantize %-5s n=%-5d %s\n", qw_type_name(vt), n, bad ? "FAIL" : "bit-exact");
    failures += bad != 0;
    free(x); free(a); free(b);
}

static void test_f16(void) {
    int bad = 0;
    for (uint32_t h = 0; h < 65536; h++) {
        float f = qw_f16_to_f32((qw_f16) h);
        if (f != f) continue;   // NaN
        if (qw_f32_to_f16(f) != h && !(f == 0 && (h & 0x7fff) == 0)) bad++;
    }
    for (int i = 0; i < 100000; i++) {
        float f = rndf() * 70000.f;
        uint16_t a = qw_f32_to_f16(f);
        uint16_t b = (uint16_t) _cvtss_sh(f, 0);
        if (a != b) bad++;
    }
    printf("  fp16 round trip and vs F16C: %s\n", bad ? "FAIL" : "ok");
    failures += bad != 0;
}

// elementwise ops and the f32 dot copy ggml's operation order: scalar and AVX2 must be bit-identical
static void test_elementwise(void) {
    qw_kernels sc, av;
    qw_kernels_init_scalar(&sc);
    qw_kernels_init_avx2(&av);
    enum { N = 4099 };   // not a multiple of 8: exercises the libm tail
    static float x[N], g[N], y1[N], y2[N];
    for (int i = 0; i < N; i++) { x[i] = rndf() * 30.0f; g[i] = rndf() * 4.0f; }
    x[0] = 0.0f; x[1] = -0.0f; x[2] = 88.0f; x[3] = -103.0f; x[4] = 120.0f; x[5] = -130.0f;   // range edges
    int bad = 0;
    sc.silu(N, y1, x); av.silu(N, y2, x);
    for (int i = 0; i < N; i++) bad += memcmp(&y1[i], &y2[i], 4) != 0;
    printf("  silu     n=%d  %s\n", N, bad ? "NOT bit-identical" : "bit-identical  ok");
    failures += bad != 0; bad = 0;
    sc.sigmoid(N, y1, x); av.sigmoid(N, y2, x);
    for (int i = 0; i < N; i++) bad += memcmp(&y1[i], &y2[i], 4) != 0;
    printf("  sigmoid  n=%d  %s\n", N, bad ? "NOT bit-identical" : "bit-identical  ok");
    failures += bad != 0; bad = 0;
    sc.swiglu(N, y1, x, g); av.swiglu(N, y2, x, g);
    for (int i = 0; i < N; i++) bad += memcmp(&y1[i], &y2[i], 4) != 0;
    printf("  swiglu   n=%d  %s\n", N, bad ? "NOT bit-identical" : "bit-identical  ok");
    failures += bad != 0; bad = 0;
    float mx = x[0];
    for (int i = 1; i < 256; i++) mx = x[i] > mx ? x[i] : mx;
    const double s1 = sc.softmax_exp(256, y1, x, mx), s2 = av.softmax_exp(256, y2, x, mx);
    for (int i = 0; i < 256; i++) bad += memcmp(&y1[i], &y2[i], 4) != 0;
    bad += s1 != s2;
    printf("  softmax  n=256   %s\n", bad ? "NOT bit-identical" : "bit-identical  ok");
    failures += bad != 0; bad = 0;
    // exp accuracy against libm (ggml's routine: max error ~1.5 ulp)
    double worst = 0;
    for (int i = 0; i < N; i++) {
        float v = x[i] > 80 ? 80 : x[i];
        sc.softmax_exp(1, y1, &v, 0.0f);   // tail path = libm
        av.softmax_exp(8, y2, (float[8]) { v, v, v, v, v, v, v, v }, 0.0f);
        const double r = fabs((double) y2[0] - y1[0]) / (fabs((double) y1[0]) + 1e-38);
        worst = r > worst ? r : worst;
    }
    printf("  v_expf   rel err vs libm %.2e  %s\n", worst, worst < 1e-6 ? "ok" : "TOO LARGE");
    failures += worst >= 1e-6;
    for (int n = 1; n <= 300; n += 37) {
        const float a = sc.dot[QW_F32](n, x, g), b = av.dot[QW_F32](n, x, g);
        bad += memcmp(&a, &b, 4) != 0;
    }
    printf("  dot F32 scalar vs AVX2  %s\n", bad ? "NOT bit-identical" : "bit-identical  ok");
    failures += bad != 0; bad = 0;
    {
        static qw_f16 h[N];
        for (int i = 0; i < N; i++) { h[i] = qw_f32_to_f16(g[i]); y1[i] = y2[i] = x[i]; }
        sc.axpy_f16(N, y1, h, 0.37f); av.axpy_f16(N, y2, h, 0.37f);
        for (int i = 0; i < N; i++) bad += memcmp(&y1[i], &y2[i], 4) != 0;
        printf("  axpy f16 n=%d  %s\n", N, bad ? "NOT bit-identical" : "bit-identical  ok");
        failures += bad != 0;
    }
}

// AVX-VNNI kernels: bit-identical to the AVX2 ones (dot and dotn, nx 1..4) on every type they replace
static void test_vnni(void) {
    if (!qw_cpu_has_avxvnni()) { printf("  avx-vnni: this CPU has none, skipped\n"); return; }
    qw_kernels av, vn;
    qw_kernels_init_avx2(&av);
    qw_kernels_init_avxvnni(&vn);
    for (int type = 0; type < QW_NTYPES; type++) {
        if (vn.dot[type] == av.dot[type] && vn.dotn[type] == av.dotn[type]) continue;
        const int vt = qw_vec_dot_type(type);
        int bad = 0;
        for (int n = 256; n <= 4096; n *= 4) {
            const size_t qb = qw_row_bytes(vt, n);
            void *w = malloc(qw_row_bytes(type, n));
            float *x = malloc(n * sizeof(float));
            uint8_t *xq = malloc(4 * qb + 64);
            for (int trial = 0; trial < 100; trial++) {
                random_blocks(type, w, n);
                qw_k = av;
                const void *xs[4];
                for (int k = 0; k < 4; k++) {
                    for (int i = 0; i < n; i++) x[i] = rndf() * (float) (1 + 30 * (trial % 3 == 0) * (k + 1));
                    qw_quantize_act(vt, x, xq + k * qb, n);
                    xs[k] = xq + k * qb;
                }
                for (int k = 0; k < 4; k++) {
                    const float a = av.dot[type](n, w, xs[k]), b = vn.dot[type](n, w, xs[k]);
                    bad += memcmp(&a, &b, 4) != 0;
                }
                if (vn.dotn[type])
                    for (int nx = 1; nx <= 4; nx++) {
                        float out[4];
                        vn.dotn[type](n, w, xs, nx, out);
                        for (int k = 0; k < nx; k++) { const float r = av.dot[type](n, w, xs[k]); bad += memcmp(&r, &out[k], 4) != 0; }
                    }
            }
            free(w); free(x); free(xq);
        }
        printf("  avx-vnni %-7s dot and dotn vs avx2  %s\n", qw_type_name(type), bad ? "NOT bit-identical" : "bit-identical  ok");
        failures += bad != 0;
    }
}

// IQ4_NL weight quantizer: the dequantized row stays close to the input (4-bit: a few % of the block max),
// and a dot with the quantized row tracks the float dot
static void test_quant_iq4_nl(void) {
    const int n = 2048;
    qw_kernels av;
    qw_kernels_init_avx2(&av);
    qw_k = av;
    float *x = malloc(n * sizeof(float)), *r = malloc(n * sizeof(float)), *a = malloc(n * sizeof(float));
    uint8_t *q = malloc(qw_row_bytes(QW_IQ4_NL, n)), *aq = malloc(qw_row_bytes(QW_Q8_0, n));
    int bad = 0;
    double worst = 0, worst_dot = 0;
    for (int trial = 0; trial < 200; trial++) {
        const float scale = (float) (1 + trial % 7) * (trial % 5 ? 1.f : 1000.f);
        for (int i = 0; i < n; i++) { x[i] = rndf() * scale; a[i] = rndf(); }
        if (trial % 13 == 0) for (int i = 0; i < 64; i++) x[i] = 0;   // all-zero blocks
        qw_quantize_iq4_nl(x, q, n);
        qw_dequant_row(QW_IQ4_NL, q, r, n);
        for (int b = 0; b < n / 32; b++) {
            float amax = 0, err = 0;
            for (int j = 0; j < 32; j++) { amax = fmaxf(amax, fabsf(x[b * 32 + j])); err = fmaxf(err, fabsf(r[b * 32 + j] - x[b * 32 + j])); }
            const double rel = amax > 0 ? err / amax : err;
            if (rel > worst) worst = rel;
            if (rel > 0.2) bad++;
        }
        double ref = 0, nx = 0, na = 0;
        for (int i = 0; i < n; i++) { ref += (double) x[i] * a[i]; nx += (double) x[i] * x[i]; na += (double) a[i] * a[i]; }
        qw_quantize_act(QW_Q8_0, a, aq, n);
        const double d = fabs(qw_k.dot[QW_IQ4_NL](n, q, aq) - ref) / sqrt(nx * na);
        if (d > worst_dot) worst_dot = d;
        if (d > 0.02) bad++;
    }
    printf("  quantize IQ4_NL weights: worst block error %.1f%% of its max, worst dot error %.4f of |x||a|  %s\n",
           100 * worst, worst_dot, bad ? "FAIL" : "ok");
    failures += bad != 0;
    free(x); free(r); free(a); free(q); free(aq);
}

int main(void) {
    if (!qw_cpu_has_avx2()) { printf("no AVX2: only scalar kernels exist, nothing to compare\n"); return 0; }
    printf("kernel tests\n");
    test_f16();
    test_quant(QW_Q8_0, 2048);
    test_quant(QW_Q8_K, 2048);
    const int types[] = { QW_F32, QW_F16, QW_BF16, QW_Q8_0, QW_IQ4_NL, QW_Q4_K, QW_Q5_K, QW_Q6_K, QW_IQ4_XS };
    const int sizes[] = { 256, 512, 2048, 4096 };
    for (size_t t = 0; t < sizeof types / sizeof types[0]; t++)
        for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++) test_dot(types[t], sizes[s]);
    for (size_t t = 0; t < sizeof types / sizeof types[0]; t++) { test_dotn(types[t], 256); test_dotn(types[t], 2048); }
    test_elementwise();
    test_vnni();
    test_quant_iq4_nl();
    printf(failures ? "FAILED (%d)\n" : "all kernel tests passed\n", failures);
    return failures != 0;
}
