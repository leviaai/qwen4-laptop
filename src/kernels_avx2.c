// AVX2 + FMA + F16C kernels. Built with -march=x86-64-v3; only called after the CPUID check.
// Never uses AVX-512.
#include <immintrin.h>
#include <math.h>
#include "kernels.h"

static inline float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

static inline int hsum_i32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtsi128_si32(s);
}

// signed int8 x signed int8 -> 16 int32 pair sums (8 lanes)
static inline __m256i mul_sum_i8(__m256i a, __m256i b) {
    const __m256i ax = _mm256_sign_epi8(a, a);
    const __m256i sy = _mm256_sign_epi8(b, a);
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
}

static inline float f16(qw_f16 h) { return _cvtsh_ss(h); }

// ---------------------------------------------------------------- activation quantization

static void quantize_q8_0_avx2(const float *x, void *vy, int n) {
    block_q8_0 *y = vy;
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (int i = 0; i < n / QK8_0; i++) {
        __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16), v3 = _mm256_loadu_ps(x + 24);
        x += 32;
        __m256 m = _mm256_andnot_ps(sign, v0);
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v1));
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v2));
        m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v3));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(m, 1), _mm256_castps256_ps128(m));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        const float d = amax / 127.f;
        y[i].d = _cvtss_sh(d, 0);
        const __m256 mul = _mm256_set1_ps(amax != 0.0f ? 127.f / amax : 0.0f);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        i0 = _mm256_permutevar8x32_epi32(i0, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256((__m256i *) y[i].qs, i0);
    }
}

// ---------------------------------------------------------------- dot products

// same operation order as ggml_vec_dot_f32 (AVX2): 4 accumulators over steps of 32, fixed reduction
static float dot_f32_avx2(int n, const void *vw, const void *vx) {
    const float *w = vw, *x = vx;
    __m256 a[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    const int np = n & ~31;
    for (int i = 0; i < np; i += 32)
        for (int j = 0; j < 4; j++) a[j] = _mm256_fmadd_ps(_mm256_loadu_ps(w + i + 8 * j), _mm256_loadu_ps(x + i + 8 * j), a[j]);
    a[0] = _mm256_add_ps(a[0], a[2]);
    a[1] = _mm256_add_ps(a[1], a[3]);
    a[0] = _mm256_add_ps(a[0], a[1]);
    const __m128 t0 = _mm_add_ps(_mm256_castps256_ps128(a[0]), _mm256_extractf128_ps(a[0], 1));
    const __m128 t1 = _mm_hadd_ps(t0, t0);
    float s = _mm_cvtss_f32(_mm_hadd_ps(t1, t1));
    for (int i = np; i < n; i++) s += w[i] * x[i];
    return s;
}

static float dot_f16_avx2(int n, const void *vw, const void *vx) {
    const qw_f16 *w = vw, *x = vx;
    __m256 a = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8)
        a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w + i))),
                            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i))), a);
    float s = hsum8(a);
    for (; i < n; i++) s += f16(w[i]) * f16(x[i]);
    return s;
}

static inline __m256 bf16x8(const qw_bf16 *p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p)), 16));
}

static float dot_bf16_avx2(int n, const void *vw, const void *vx) {
    const qw_bf16 *w = vw, *x = vx;
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(bf16x8(w + i), bf16x8(x + i), a0);
        a1 = _mm256_fmadd_ps(bf16x8(w + i + 8), bf16x8(x + i + 8), a1);
    }
    float s = hsum8(_mm256_add_ps(a0, a1));
    for (; i < n; i++) s += qw_bf16_to_f32(w[i]) * qw_bf16_to_f32(x[i]);
    return s;
}

static float dot_q8_0_avx2(int n, const void *vw, const void *vx) {
    const block_q8_0 *x = vw, *y = vx;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK8_0; i++) {
        const __m256 d = _mm256_set1_ps(f16(x[i].d) * f16(y[i].d));
        const __m256i p = mul_sum_i8(_mm256_loadu_si256((const __m256i *) x[i].qs), _mm256_loadu_si256((const __m256i *) y[i].qs));
        acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc);
    }
    return hsum8(acc);
}

static float dot_iq4_nl_avx2(int n, const void *vw, const void *vx) {
    const block_iq4_nl *x = vw;
    const block_q8_0 *y = vx;
    const __m128i tbl = _mm_loadu_si128((const __m128i *) qw_kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0xf);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK4_NL; i++) {
        const __m128i q = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
        const __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
        const __m256i w = _mm256_set_m128i(hi, lo);
        const __m256i p = mul_sum_i8(w, _mm256_loadu_si256((const __m256i *) y[i].qs));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(f16(x[i].d) * f16(y[i].d)), _mm256_cvtepi32_ps(p), acc);
    }
    return hsum8(acc);
}

static inline void unpack_k_scales(const uint8_t *s12, uint8_t *scales, uint8_t *mins) {
    const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    uint32_t utmp[4];
    memcpy(utmp, s12, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;
    memcpy(scales, &utmp[0], 8);
    memcpy(mins, &utmp[2], 8);
}

static inline int mins_dot(const int16_t *bsums, const uint8_t *mins) {
    // sum_j bsums[j] * mins[j/2], j = 0..15
    const __m256i b = _mm256_loadu_si256((const __m256i *) bsums);
    const __m128i m8 = _mm_loadl_epi64((const __m128i *) mins);
    const __m128i m16 = _mm_cvtepu8_epi16(m8);                       // 8 x int16
    const __m256i mm = _mm256_set_m128i(_mm_unpackhi_epi16(m16, m16), _mm_unpacklo_epi16(m16, m16));
    return hsum_i32_8(_mm256_madd_epi16(b, mm));
}

static float dot_q4_K_avx2(int n, const void *vw, const void *vx) {
    const block_q4_K *x = vw;
    const block_q8_K *y = vx;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    float accm = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        unpack_k_scales(x[i].scales, sc, mn);
        const float d = f16(x[i].d) * y[i].d;
        const float dmin = f16(x[i].dmin) * y[i].d;
        accm -= dmin * mins_dot(y[i].bsums, mn);
        __m256i sumi = _mm256_setzero_si256();
        const uint8_t *q4 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        for (int j = 0; j < QK_K / 64; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *) q4);
            const __m256i lo = _mm256_and_si256(bits, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            __m256i plo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *) q8));
            __m256i phi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *) (q8 + 32)));
            plo = _mm256_madd_epi16(plo, _mm256_set1_epi16(sc[2 * j]));
            phi = _mm256_madd_epi16(phi, _mm256_set1_epi16(sc[2 * j + 1]));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(plo, phi));
            q4 += 32; q8 += 64;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc) + accm;
}

static float dot_q5_K_avx2(int n, const void *vw, const void *vx) {
    const block_q5_K *x = vw;
    const block_q8_K *y = vx;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i b16 = _mm256_set1_epi8(16);
    __m256 acc = _mm256_setzero_ps();
    float accm = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        unpack_k_scales(x[i].scales, sc, mn);
        const float d = f16(x[i].d) * y[i].d;
        const float dmin = f16(x[i].dmin) * y[i].d;
        accm -= dmin * mins_dot(y[i].bsums, mn);
        __m256i sumi = _mm256_setzero_si256();
        const uint8_t *q4 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        const __m256i hbits = _mm256_loadu_si256((const __m256i *) x[i].qh);
        for (int j = 0; j < QK_K / 64; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *) q4);
            // high bit for sub-block 2j is bit 2j of qh, for 2j+1 it is bit 2j+1
            const __m256i hlo = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1 << (2 * j)))),
                                                                  _mm256_set1_epi8((char) (1 << (2 * j)))), b16);
            const __m256i hhi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1 << (2 * j + 1)))),
                                                                  _mm256_set1_epi8((char) (1 << (2 * j + 1)))), b16);
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(bits, m4), hlo);
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), hhi);
            __m256i plo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *) q8));
            __m256i phi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *) (q8 + 32)));
            plo = _mm256_madd_epi16(plo, _mm256_set1_epi16(sc[2 * j]));
            phi = _mm256_madd_epi16(phi, _mm256_set1_epi16(sc[2 * j + 1]));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(plo, phi));
            q4 += 32; q8 += 64;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc) + accm;
}

static float dot_q6_K_avx2(int n, const void *vw, const void *vx) {
    const block_q6_K *x = vw;
    const block_q8_K *y = vx;
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < n / QK_K; i++) {
        const float d = f16(x[i].d) * y[i].d;
        const uint8_t *ql = x[i].ql, *qh = x[i].qh;
        const int8_t *q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        int corr = 0;   // 32 * sum_j scale_j * bsum_j, subtracted at the end (q6 is stored with +32 offset)
        for (int j = 0; j < 16; j++) corr += x[i].scales[j] * y[i].bsums[j];
        for (int c = 0; c < 2; c++) {   // two halves of 128
            const __m256i l0 = _mm256_loadu_si256((const __m256i *) ql);
            const __m256i l1 = _mm256_loadu_si256((const __m256i *) (ql + 32));
            const __m256i h = _mm256_loadu_si256((const __m256i *) qh);
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(h, m2), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m2), 4));
            const __m256i qq[4] = { q0, q1, q2, q3 };
            const int8_t *sc = x[i].scales + c * 8;
            for (int k = 0; k < 4; k++) {
                // 32 values = two sub-blocks of 16 with scales sc[2k], sc[2k+1]
                __m256i p = _mm256_maddubs_epi16(qq[k], _mm256_loadu_si256((const __m256i *) (q8 + 32 * k)));
                const __m256i s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * k + 1]), _mm_set1_epi16(sc[2 * k]));
                sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s));
            }
            ql += 64; qh += 32; q8 += 128;
        }
        sumi = _mm256_sub_epi32(sumi, _mm256_setr_epi32(32 * corr, 0, 0, 0, 0, 0, 0, 0));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc);
}

static float dot_iq4_xs_avx2(int n, const void *vw, const void *vx) {
    const block_iq4_xs *x = vw;
    const block_q8_K *y = vx;
    const __m128i tbl = _mm_loadu_si128((const __m128i *) qw_kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0xf);
    __m256 acc = _mm256_setzero_ps();
    for (int ibl = 0; ibl < n / QK_K; ibl++) {
        const float d = f16(x[ibl].d) * y[ibl].d;
        const uint8_t *qs = x[ibl].qs;
        const int8_t *q8 = y[ibl].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib++) {
            const int ls = ((x[ibl].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[ibl].scales_h >> 2 * ib) & 3) << 4);
            const __m128i q = _mm_loadu_si128((const __m128i *) qs);
            const __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            const __m256i p = mul_sum_i8(_mm256_set_m128i(hi, lo), _mm256_loadu_si256((const __m256i *) q8));
            sumi = _mm256_add_epi32(sumi, _mm256_mullo_epi32(p, _mm256_set1_epi32(ls - 32)));
            qs += 16; q8 += 32;
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum8(acc);
}

// ---------------------------------------------------------------- elementwise (copied numerics of ggml's AVX2 path)
static inline __m256 v_expf(__m256 x) {
    const __m256 r = _mm256_set1_ps(0x1.8p23f);
    const __m256 z = _mm256_fmadd_ps(x, _mm256_set1_ps(0x1.715476p+0f), r);
    const __m256 n = _mm256_sub_ps(z, r);
    const __m256 b = _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.7f7d1cp-20f), _mm256_fnmadd_ps(n, _mm256_set1_ps(0x1.62e4p-1f), x));
    const __m256i e = _mm256_slli_epi32(_mm256_castps_si256(z), 23);
    const __m256 k = _mm256_castsi256_ps(_mm256_add_epi32(e, _mm256_castps_si256(_mm256_set1_ps(1))));
    const __m256i c = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(126), _CMP_GT_OQ));
    const __m256 u = _mm256_mul_ps(b, b);
    const __m256 j = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(0x1.0e4020p-7f), b, _mm256_set1_ps(0x1.573e2ep-5f)), u,
                                                     _mm256_fmadd_ps(_mm256_set1_ps(0x1.555e66p-3f), b, _mm256_set1_ps(0x1.fffdb6p-2f))),
                                     u, _mm256_mul_ps(_mm256_set1_ps(0x1.ffffecp-1f), b));
    if (!_mm256_movemask_ps(_mm256_castsi256_ps(c))) return _mm256_fmadd_ps(j, k, k);
    const __m256i g = _mm256_and_si256(_mm256_castps_si256(_mm256_cmp_ps(n, _mm256_setzero_ps(), _CMP_LE_OQ)), _mm256_set1_epi32((int) 0x82000000u));
    const __m256 s1 = _mm256_castsi256_ps(_mm256_add_epi32(g, _mm256_set1_epi32(0x7f000000)));
    const __m256 s2 = _mm256_castsi256_ps(_mm256_sub_epi32(e, g));
    const __m256i d = _mm256_castps_si256(_mm256_cmp_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.f), n), _mm256_set1_ps(192), _CMP_GT_OQ));
    return _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(d), _mm256_mul_ps(s1, s1)),
                        _mm256_andnot_ps(_mm256_castsi256_ps(d),
                                         _mm256_or_ps(_mm256_and_ps(_mm256_castsi256_ps(c), _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), s1)),
                                                      _mm256_andnot_ps(_mm256_castsi256_ps(c), _mm256_fmadd_ps(k, j, k)))));
}

static inline __m256 v_silu(__m256 x) {
    const __m256 e = v_expf(_mm256_sub_ps(_mm256_setzero_ps(), x));
    return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1), e));
}

static void silu_avx2(int n, float *y, const float *x) {
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, v_silu(_mm256_loadu_ps(x + i)));
    for (; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

static void sigmoid_avx2(int n, float *y, const float *x) {
    int i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_set1_ps(1), _mm256_add_ps(_mm256_set1_ps(1), v_expf(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_loadu_ps(x + i))))));
    for (; i < n; i++) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

static void swiglu_avx2(int n, float *y, const float *x, const float *g) {
    int i = 0;
    for (; i + 7 < n; i += 8) _mm256_storeu_ps(y + i, _mm256_mul_ps(v_silu(_mm256_loadu_ps(x + i)), _mm256_loadu_ps(g + i)));
    for (; i < n; i++) y[i] = (x[i] / (1.0f + expf(-x[i]))) * g[i];
}

static double softmax_exp_avx2(int n, float *y, const float *x, float max) {
    int i = 0;
    double sum = 0;
    for (; i + 7 < n; i += 8) {
        const __m256 val = v_expf(_mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(max)));
        _mm256_storeu_ps(y + i, val);
        __m128 v2 = _mm_add_ps(_mm256_extractf128_ps(val, 1), _mm256_castps256_ps128(val));
        v2 = _mm_add_ps(v2, _mm_movehl_ps(v2, v2));
        v2 = _mm_add_ss(v2, _mm_movehdup_ps(v2));
        sum += (double) _mm_cvtss_f32(v2);
    }
    for (; i < n; i++) { y[i] = expf(x[i] - max); sum += (double) y[i]; }
    return sum;
}

// ---------------------------------------------------------------- multi-token dot products
// out[k] = dot(w, x[k]) for k < nx <= 4: the weight block is loaded and unpacked once and applied to
// every activation row. Each row's accumulation is the single-row kernel's, step for step, so the
// results are bit-identical to calling dot nx times (tests/test_kernels.c checks this).
#define AI static inline __attribute__((always_inline))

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
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), _mm256_set1_epi16(1));
            acc[k] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p), acc[k]);
        }
    }
    for (int k = 0; k < NX; k++) out[k] = hsum8(acc[k]);
}

AI void q4_K_n(int n, const void *vw, const void *const *vx, float *out, const int NX) {
    const block_q4_K *x = vw;
    const block_q8_K *y[4];
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc[4];
    float accm[4];
    for (int k = 0; k < NX; k++) { y[k] = vx[k]; acc[k] = _mm256_setzero_ps(); accm[k] = 0; }
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        unpack_k_scales(x[i].scales, sc, mn);
        const float xd = f16(x[i].d), xm = f16(x[i].dmin);
        __m256i sumi[4];
        for (int k = 0; k < NX; k++) { accm[k] -= xm * y[k][i].d * mins_dot(y[k][i].bsums, mn); sumi[k] = _mm256_setzero_si256(); }
        const uint8_t *q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *) q4);
            const __m256i lo = _mm256_and_si256(bits, m4);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
            const __m256i s0 = _mm256_set1_epi16(sc[2 * j]), s1 = _mm256_set1_epi16(sc[2 * j + 1]);
            for (int k = 0; k < NX; k++) {
                const int8_t *q8 = y[k][i].qs + 64 * j;
                __m256i plo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *) q8));
                __m256i phi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *) (q8 + 32)));
                plo = _mm256_madd_epi16(plo, s0);
                phi = _mm256_madd_epi16(phi, s1);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(plo, phi));
            }
            q4 += 32;
        }
        for (int k = 0; k < NX; k++) acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(xd * y[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
    }
    for (int k = 0; k < NX; k++) out[k] = hsum8(acc[k]) + accm[k];
}

AI void q5_K_n(int n, const void *vw, const void *const *vx, float *out, const int NX) {
    const block_q5_K *x = vw;
    const block_q8_K *y[4];
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i b16 = _mm256_set1_epi8(16);
    __m256 acc[4];
    float accm[4];
    for (int k = 0; k < NX; k++) { y[k] = vx[k]; acc[k] = _mm256_setzero_ps(); accm[k] = 0; }
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t sc[8], mn[8];
        unpack_k_scales(x[i].scales, sc, mn);
        const float xd = f16(x[i].d), xm = f16(x[i].dmin);
        __m256i sumi[4];
        for (int k = 0; k < NX; k++) { accm[k] -= xm * y[k][i].d * mins_dot(y[k][i].bsums, mn); sumi[k] = _mm256_setzero_si256(); }
        const uint8_t *q4 = x[i].qs;
        const __m256i hbits = _mm256_loadu_si256((const __m256i *) x[i].qh);
        for (int j = 0; j < QK_K / 64; j++) {
            const __m256i bits = _mm256_loadu_si256((const __m256i *) q4);
            const __m256i hlo = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1 << (2 * j)))),
                                                                  _mm256_set1_epi8((char) (1 << (2 * j)))), b16);
            const __m256i hhi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(hbits, _mm256_set1_epi8((char) (1 << (2 * j + 1)))),
                                                                  _mm256_set1_epi8((char) (1 << (2 * j + 1)))), b16);
            const __m256i lo = _mm256_or_si256(_mm256_and_si256(bits, m4), hlo);
            const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), hhi);
            const __m256i s0 = _mm256_set1_epi16(sc[2 * j]), s1 = _mm256_set1_epi16(sc[2 * j + 1]);
            for (int k = 0; k < NX; k++) {
                const int8_t *q8 = y[k][i].qs + 64 * j;
                __m256i plo = _mm256_maddubs_epi16(lo, _mm256_loadu_si256((const __m256i *) q8));
                __m256i phi = _mm256_maddubs_epi16(hi, _mm256_loadu_si256((const __m256i *) (q8 + 32)));
                plo = _mm256_madd_epi16(plo, s0);
                phi = _mm256_madd_epi16(phi, s1);
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_add_epi32(plo, phi));
            }
            q4 += 32;
        }
        for (int k = 0; k < NX; k++) acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(xd * y[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
    }
    for (int k = 0; k < NX; k++) out[k] = hsum8(acc[k]) + accm[k];
}

AI void q6_K_n(int n, const void *vw, const void *const *vx, float *out, const int NX) {
    const block_q6_K *x = vw;
    const block_q8_K *y[4];
    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m256i m2 = _mm256_set1_epi8(3);
    __m256 acc[4];
    for (int k = 0; k < NX; k++) { y[k] = vx[k]; acc[k] = _mm256_setzero_ps(); }
    for (int i = 0; i < n / QK_K; i++) {
        const float xd = f16(x[i].d);
        const uint8_t *ql = x[i].ql, *qh = x[i].qh;
        __m256i sumi[4];
        int corr[4];
        for (int k = 0; k < NX; k++) {
            sumi[k] = _mm256_setzero_si256();
            corr[k] = 0;
            for (int j = 0; j < 16; j++) corr[k] += x[i].scales[j] * y[k][i].bsums[j];
        }
        for (int c = 0; c < 2; c++) {
            const __m256i l0 = _mm256_loadu_si256((const __m256i *) ql);
            const __m256i l1 = _mm256_loadu_si256((const __m256i *) (ql + 32));
            const __m256i h = _mm256_loadu_si256((const __m256i *) qh);
            const __m256i q0 = _mm256_or_si256(_mm256_and_si256(l0, m4), _mm256_slli_epi16(_mm256_and_si256(h, m2), 4));
            const __m256i q1 = _mm256_or_si256(_mm256_and_si256(l1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 2), m2), 4));
            const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 4), m2), 4));
            const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(h, 6), m2), 4));
            const __m256i qq[4] = { q0, q1, q2, q3 };
            const int8_t *sc = x[i].scales + c * 8;
            for (int kk = 0; kk < 4; kk++) {
                const __m256i s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * kk + 1]), _mm_set1_epi16(sc[2 * kk]));
                for (int k = 0; k < NX; k++) {
                    const __m256i p = _mm256_maddubs_epi16(qq[kk], _mm256_loadu_si256((const __m256i *) (y[k][i].qs + 128 * c + 32 * kk)));
                    sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, s));
                }
            }
            ql += 64; qh += 32;
        }
        for (int k = 0; k < NX; k++) {
            const __m256i sk = _mm256_sub_epi32(sumi[k], _mm256_setr_epi32(32 * corr[k], 0, 0, 0, 0, 0, 0, 0));
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(xd * y[k][i].d), _mm256_cvtepi32_ps(sk), acc[k]);
        }
    }
    for (int k = 0; k < NX; k++) out[k] = hsum8(acc[k]);
}

AI void iq4_xs_n(int n, const void *vw, const void *const *vx, float *out, const int NX) {
    const block_iq4_xs *x = vw;
    const block_q8_K *y[4];
    const __m128i tbl = _mm_loadu_si128((const __m128i *) qw_kvalues_iq4nl);
    const __m128i m4 = _mm_set1_epi8(0xf);
    __m256 acc[4];
    for (int k = 0; k < NX; k++) { y[k] = vx[k]; acc[k] = _mm256_setzero_ps(); }
    for (int ibl = 0; ibl < n / QK_K; ibl++) {
        const float xd = f16(x[ibl].d);
        const uint8_t *qs = x[ibl].qs;
        __m256i sumi[4];
        for (int k = 0; k < NX; k++) sumi[k] = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ib++) {
            const int ls = ((x[ibl].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[ibl].scales_h >> 2 * ib) & 3) << 4);
            const __m128i q = _mm_loadu_si128((const __m128i *) qs);
            const __m128i lo = _mm_shuffle_epi8(tbl, _mm_and_si128(q, m4));
            const __m128i hi = _mm_shuffle_epi8(tbl, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
            const __m256i w = _mm256_set_m128i(hi, lo);
            const __m256i aw = _mm256_sign_epi8(w, w);
            const __m256i vls = _mm256_set1_epi32(ls - 32);
            for (int k = 0; k < NX; k++) {
                const __m256i sy = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *) (y[k][ibl].qs + 32 * ib)), w);
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), _mm256_set1_epi16(1));
                sumi[k] = _mm256_add_epi32(sumi[k], _mm256_mullo_epi32(p, vls));
            }
            qs += 16;
        }
        for (int k = 0; k < NX; k++) acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(xd * y[k][ibl].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
    }
    for (int k = 0; k < NX; k++) out[k] = hsum8(acc[k]);
}

#define DOTN(name) \
    static void name##_avx2n(int n, const void *w, const void *const *x, int nx, float *out) { \
        switch (nx) { \
        case 1: name##_n(n, w, x, out, 1); break; \
        case 2: name##_n(n, w, x, out, 2); break; \
        case 3: name##_n(n, w, x, out, 3); break; \
        default: name##_n(n, w, x, out, 4); break; \
        } \
    }
DOTN(q8_0) DOTN(q4_K) DOTN(q5_K) DOTN(q6_K) DOTN(iq4_xs)

// y += a * x; one fused multiply-add per element, like the scalar twin, so the results are identical
static void axpy_f16_avx2(int n, float *y, const qw_f16 *x, float a) {
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (x + i))), _mm256_loadu_ps(y + i)));
    for (; i < n; i++) y[i] = fmaf(a, f16(x[i]), y[i]);
}

void qw_kernels_init_avx2(qw_kernels *k) {
    qw_kernels_init_scalar(k);
    k->name = "avx2";
    k->silu = silu_avx2;
    k->sigmoid = sigmoid_avx2;
    k->swiglu = swiglu_avx2;
    k->softmax_exp = softmax_exp_avx2;
    k->axpy_f16 = axpy_f16_avx2;
    k->dotn[QW_Q8_0] = q8_0_avx2n;
    k->dotn[QW_Q4_K] = q4_K_avx2n;
    k->dotn[QW_Q5_K] = q5_K_avx2n;
    k->dotn[QW_Q6_K] = q6_K_avx2n;
    k->dotn[QW_IQ4_XS] = iq4_xs_avx2n;
    k->dot[QW_F32] = dot_f32_avx2;
    k->dot[QW_F16] = dot_f16_avx2;
    k->dot[QW_BF16] = dot_bf16_avx2;
    k->dot[QW_Q8_0] = dot_q8_0_avx2;
    k->dot[QW_IQ4_NL] = dot_iq4_nl_avx2;
    k->dot[QW_Q4_K] = dot_q4_K_avx2;
    k->dot[QW_Q5_K] = dot_q5_K_avx2;
    k->dot[QW_Q6_K] = dot_q6_K_avx2;
    k->dot[QW_IQ4_XS] = dot_iq4_xs_avx2;
    k->quantize_q8_0 = quantize_q8_0_avx2;
}
