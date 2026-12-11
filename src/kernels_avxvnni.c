// AVX-VNNI kernels (Intel 12th gen and newer, AMD Zen 5): built with -march=x86-64-v3 -mavxvnni and only
// installed after CPUID reports avxvnni (cpu.c). Never uses AVX-512.
//
// VPDPBUSD multiplies 4 unsigned by 4 signed bytes and adds the 4 products into an int32 lane: the same
// grouping as the AVX2 kernels' maddubs (pairs into int16) then madd (pairs of those into int32), whose
// int16 step cannot saturate here (|w| <= 128 times |x| <= 127, two products). So every int32 lane, and
// with it every float result, is identical to the AVX2 and scalar kernels (tests/test_kernels.c checks).
#include <immintrin.h>
#include "kernels.h"

static inline float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

static inline float f16(qw_f16 h) { return _cvtsh_ss(h); }

// signed int8 x signed int8 -> 8 int32 sums of 4 products
static inline __m256i mul_sum_i8(__m256i a, __m256i b) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
}

static float dot_q8_0_vnni(int n, const void *vw, const void *vx) {
    const block_q8_0 *x = vw, *y = vx;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK8_0; i++) {
        const __m256 d = _mm256_set1_ps(f16(x[i].d) * f16(y[i].d));
        const __m256i p = mul_sum_i8(_mm256_loadu_si256((const __m256i *) x[i].qs), _mm256_loadu_si256((const __m256i *) y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc);
    }
    return hsum8(acc);
}

#define AI static inline __attribute__((always_inline))

// out[k] = dot(w, x[k]) for k < nx <= 4, each row accumulated exactly like dot_q8_0_vnni
AI void q8_0_n(int n, const void *vw, const void *const *vx, float *out, const int NX) {
    const block_q8_0 *x = vw;
    const block_q8_0 *y[4];
    __m256 acc[4];
    for (int k = 0; k < NX; k++) { y[k] = vx[k]; acc[k] = _mm256_setzero_ps(); }
    for (int i = 0; i < n / QK8_0; i++) {
        const __m256i w = _mm256_loadu_si256((const __m256i *) x[i].qs);
        const __m256i aw = _mm256_sign_epi8(w, w);
        const float dw = f16(x[i].d);
        for (int k = 0; k < NX; k++) {
            const __m256 d = _mm256_set1_ps(dw * f16(y[k][i].d));
            const __m256i sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) y[k][i].qs), w);
            const __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sy);
            acc[k] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc[k]);
        }
    }
    for (int k = 0; k < NX; k++) out[k] = hsum8(acc[k]);
}

#define DOTN(name) \
    static void name##_vnnin(int n, const void *w, const void *const *x, int nx, float *out) { \
        switch (nx) { \
        case 1: name##_n(n, w, x, out, 1); break; \
        case 2: name##_n(n, w, x, out, 2); break; \
        case 3: name##_n(n, w, x, out, 3); break; \
        default: name##_n(n, w, x, out, 4); break; \
        } \
    }
DOTN(q8_0)

void qw_kernels_init_avxvnni(qw_kernels *k) {
    qw_kernels_init_avx2(k);
    k->name = "avx2+vnni";
    k->dot[QW_Q8_0] = dot_q8_0_vnni;
    k->dotn[QW_Q8_0] = q8_0_vnnin;
}
