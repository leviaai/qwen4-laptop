// Kernel dispatch table, filled once at startup from CPUID (cpu.c).
#ifndef QW_KERNELS_H
#define QW_KERNELS_H

#include "quants.h"

// dot of one weight row (n elements, weight type) with an activation row already in that type's vec_dot format
typedef float (*qw_dot_fn)(int n, const void *w, const void *x);

typedef struct {
    const char *name;
    qw_dot_fn dot[QW_NTYPES];
    void (*quantize_q8_0)(const float *x, void *y, int n);
    void (*quantize_q8_K)(const float *x, void *y, int n);
    // dot of nr weight rows with one activation: out[i] = dot(w + i*row_bytes, x); may be NULL
    void (*dot_rows[QW_NTYPES])(int n, const void *w, size_t row_bytes, int nr, const void *x, float *out);
    // elementwise ops with ggml's exact numerics (AVX2 path: ggml_v_expf in blocks of 8, libm tail)
    void (*silu)(int n, float *y, const float *x);                    // y = x * sigmoid(x)
    void (*sigmoid)(int n, float *y, const float *x);                 // y = 1 / (1 + exp(-x)); y may be x
    void (*swiglu)(int n, float *y, const float *x, const float *g);  // y = silu(x) * g
    double (*softmax_exp)(int n, float *y, const float *x, float max);// y = exp(x - max); returns the sum
    void (*axpy_f16)(int n, float *y, const qw_f16 *x, float a);      // y += a * x (fused multiply-add)
    // out[k] = dot(w, x[k]) for k < nx <= 4, bit-identical to dot; NULL: use qw_dotn's loop
    void (*dotn[QW_NTYPES])(int n, const void *w, const void *const *x, int nx, float *out);
} qw_kernels;

extern qw_kernels qw_k;   // the active table

// one weight row against up to 4 activation rows (falls back to single dots)
static inline void qw_dotn(int type, int n, const void *w, const void *const *x, int nx, float *out) {
    if (qw_k.dotn[type]) qw_k.dotn[type](n, w, x, nx, out);
    else for (int k = 0; k < nx; k++) out[k] = qw_k.dot[type](n, w, x[k]);
}

void qw_kernels_init_scalar(qw_kernels *k);
void qw_kernels_init_avx2(qw_kernels *k);    // only call when CPUID reports AVX2 + FMA + F16C
void qw_kernels_init_avxvnni(qw_kernels *k); // AVX2 plus AVX-VNNI dot products; only when CPUID reports avxvnni

#define qw_vec_silu(n, y, x) qw_k.silu(n, y, x)
#define qw_vec_swiglu(n, y, x, g) qw_k.swiglu(n, y, x, g)

// activation conversion into a weight type's vec_dot format; returns bytes written
size_t qw_quantize_act(int vec_type, const float *x, void *y, int n);
// weights to IQ4_NL (n a multiple of 32): the block's largest magnitude maps to the end of the table,
// then one least-squares refit of the scale. Load-time only (the MTP draft's copy of the output matrix).
void qw_quantize_iq4_nl(const float *x, void *y, int n);

// row dequantization (scalar; used for embeddings and n-gram rows)
void qw_dequant_row(int type, const void *src, float *dst, int n);

#endif
