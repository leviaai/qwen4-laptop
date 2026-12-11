// Plain C reference kernels. Ground truth for the tests.
// The quant formats and the dot-product arithmetic follow ggml (MIT, github.com/ggml-org/llama.cpp).
#include <math.h>
#include "kernels.h"

// The reference must round like the FMA instruction the AVX2 kernels use. glibc's fmaf does; MinGW's
// does not (it rounds the product first: a different result for about 1 in 5 inputs, measured). So on
// Windows compute it exactly: the product is exact in double, the sum is rounded to odd, and then a
// single rounding to float gives the correctly rounded fused result.
#if defined(_WIN32) && !defined(__FMA__)
#include <string.h>
static float qw_fmaf(float a, float b, float c) {
    const double p = (double) a * (double) b;
    double s = p + (double) c;
    if (!isfinite(s)) return (float) s;
    const double bp = s - p, err = (p - (s - bp)) + ((double) c - bp);   // s + err == p + c exactly
    if (err != 0) {
        uint64_t u;
        memcpy(&u, &s, 8);
        if (!(u & 1)) { u += (err > 0) == (s > 0) ? 1 : (uint64_t) -1; memcpy(&s, &u, 8); }
    }
    return (float) s;
}
#else
#define qw_fmaf fmaf
#endif

const int8_t qw_kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

qw_kernels qw_k;

// ---------------------------------------------------------------- type info

int qw_type_block(int t) {
    switch (t) {
        case QW_F32: case QW_F16: case QW_BF16: return 1;
        case QW_Q8_0: case QW_IQ4_NL: return 32;
        case QW_Q4_K: case QW_Q5_K: case QW_Q6_K: case QW_Q8_K: case QW_IQ4_XS: return QK_K;
    }
    QW_DIE("unknown type %d", t);
}

size_t qw_type_bytes(int t) {
    switch (t) {
        case QW_F32: return 4;
        case QW_F16: case QW_BF16: return 2;
        case QW_Q8_0: return sizeof(block_q8_0);
        case QW_IQ4_NL: return sizeof(block_iq4_nl);
        case QW_Q4_K: return sizeof(block_q4_K);
        case QW_Q5_K: return sizeof(block_q5_K);
        case QW_Q6_K: return sizeof(block_q6_K);
        case QW_Q8_K: return sizeof(block_q8_K);
        case QW_IQ4_XS: return sizeof(block_iq4_xs);
    }
    QW_DIE("unknown type %d", t);
}

size_t qw_row_bytes(int t, int n) {
    QW_ASSERT(n % qw_type_block(t) == 0);
    return (size_t) (n / qw_type_block(t)) * qw_type_bytes(t);
}

static const struct { const char *name; int type; } type_names[] = {
    {"F32", QW_F32}, {"F16", QW_F16}, {"BF16", QW_BF16}, {"Q8_0", QW_Q8_0}, {"Q4_K", QW_Q4_K},
    {"Q5_K", QW_Q5_K}, {"Q6_K", QW_Q6_K}, {"Q8_K", QW_Q8_K}, {"IQ4_NL", QW_IQ4_NL}, {"IQ4_XS", QW_IQ4_XS},
};

int qw_type_from_name(const char *name) {
    for (size_t i = 0; i < sizeof(type_names) / sizeof(type_names[0]); i++)
        if (!strcmp(name, type_names[i].name)) return type_names[i].type;
    return -1;
}

const char *qw_type_name(int t) {
    for (size_t i = 0; i < sizeof(type_names) / sizeof(type_names[0]); i++)
        if (type_names[i].type == t) return type_names[i].name;
    return "?";
}

int qw_vec_dot_type(int t) {
    switch (t) {
        case QW_F32: return QW_F32;
        case QW_F16: return QW_F16;
        case QW_BF16: return QW_BF16;
        case QW_Q8_0: case QW_IQ4_NL: return QW_Q8_0;
        case QW_Q4_K: case QW_Q5_K: case QW_Q6_K: case QW_IQ4_XS: return QW_Q8_K;
    }
    QW_DIE("no vec_dot type for %d", t);
}

// ---------------------------------------------------------------- activation quantization

// Matches llama.cpp's AVX2 quantize_row_q8_0 (round to nearest even, id = 127/max), which differs
// from its scalar reference (roundf, id = 1/d) in rare ties. We follow what the reference build runs.
static void quantize_q8_0_scalar(const float *x, void *vy, int n) {
    block_q8_0 *y = vy;
    for (int i = 0; i < n / QK8_0; i++) {
        float amax = 0.0f;
        for (int j = 0; j < QK8_0; j++) amax = QW_MAX(amax, fabsf(x[j]));
        const float d = amax / 127.f;
        y[i].d = qw_f32_to_f16(d);
        const float id = amax != 0.0f ? 127.f / amax : 0.0f;
        for (int j = 0; j < QK8_0; j++) y[i].qs[j] = (int8_t) nearbyintf(x[j] * id);
        x += QK8_0;
    }
}

static inline int nearest_int(float fval) {
    float val = fval + 12582912.f;
    int i; memcpy(&i, &val, sizeof(int));
    return (i & 0x007fffff) - 0x00400000;
}

static void quantize_q8_K_scalar(const float *x, void *vy, int n) {
    block_q8_K *y = vy;
    for (int i = 0; i < n / QK_K; i++) {
        float max = 0, amax = 0;
        for (int j = 0; j < QK_K; j++) {
            float ax = fabsf(x[j]);
            if (ax > amax) { amax = ax; max = x[j]; }
        }
        if (!amax) {
            y[i].d = 0;
            memset(y[i].qs, 0, QK_K);
            memset(y[i].bsums, 0, sizeof(y[i].bsums));
            x += QK_K;
            continue;
        }
        const float iscale = -127.f / max;
        for (int j = 0; j < QK_K; j++) {
            int v = nearest_int(iscale * x[j]);
            y[i].qs[j] = (int8_t) QW_MIN(127, v);
        }
        for (int j = 0; j < QK_K / 16; j++) {
            int sum = 0;
            for (int ii = 0; ii < 16; ii++) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = (int16_t) sum;
        }
        y[i].d = 1 / iscale;
        x += QK_K;
    }
}

static inline int iq4nl_index(float v) {   // nearest table entry (the table is sorted)
    int lo = 0, hi = 15;
    while (hi - lo > 1) { const int mid = (lo + hi) / 2; if (v < qw_kvalues_iq4nl[mid]) hi = mid; else lo = mid; }
    return v - qw_kvalues_iq4nl[lo] <= qw_kvalues_iq4nl[hi] - v ? lo : hi;
}

void qw_quantize_iq4_nl(const float *x, void *vy, int n) {
    block_iq4_nl *y = vy;
    for (int b = 0; b < n / QK4_NL; b++) {
        const float *xb = x + b * QK4_NL;
        float amax = 0, max = 0;
        for (int j = 0; j < QK4_NL; j++) if (fabsf(xb[j]) > amax) { amax = fabsf(xb[j]); max = xb[j]; }
        uint8_t q[QK4_NL];
        float d = 0;
        if (amax > 0) {
            const float id = (float) qw_kvalues_iq4nl[0] / max;   // the largest magnitude maps to -127
            double sqx = 0, sq2 = 0;
            for (int j = 0; j < QK4_NL; j++) {
                q[j] = (uint8_t) iq4nl_index(xb[j] * id);
                const double k = qw_kvalues_iq4nl[q[j]];
                sqx += k * xb[j]; sq2 += k * k;
            }
            d = sq2 > 0 ? (float) (sqx / sq2) : 0;
        } else {
            for (int j = 0; j < QK4_NL; j++) q[j] = 8;   // table value 1, times d = 0
        }
        y[b].d = qw_f32_to_f16(d);
        for (int j = 0; j < QK4_NL / 2; j++) y[b].qs[j] = (uint8_t) (q[j] | q[j + QK4_NL / 2] << 4);
    }
}

size_t qw_quantize_act(int vt, const float *x, void *y, int n) {
    switch (vt) {
        case QW_F32: memcpy(y, x, (size_t) n * 4); return (size_t) n * 4;
        case QW_F16: { qw_f16 *o = y; for (int i = 0; i < n; i++) o[i] = qw_f32_to_f16(x[i]); return (size_t) n * 2; }
        case QW_BF16: { qw_bf16 *o = y; for (int i = 0; i < n; i++) o[i] = qw_f32_to_bf16(x[i]); return (size_t) n * 2; }
        case QW_Q8_0: qw_k.quantize_q8_0(x, y, n); return qw_row_bytes(QW_Q8_0, n);
        case QW_Q8_K: qw_k.quantize_q8_K(x, y, n); return qw_row_bytes(QW_Q8_K, n);
    }
    QW_DIE("bad activation type %d", vt);
}

// ---------------------------------------------------------------- dot products

// same operation order as the AVX2 kernel (and ggml_vec_dot_f32), so both are bit-identical
static float dot_f32(int n, const void *vw, const void *vx) {
    const float *w = vw, *x = vx;
    float a[4][8] = { { 0 } };
    const int np = n & ~31;
    for (int i = 0; i < np; i += 32)
        for (int j = 0; j < 4; j++)
            for (int l = 0; l < 8; l++) a[j][l] = qw_fmaf(w[i + 8 * j + l], x[i + 8 * j + l], a[j][l]);
    float r[8], t0[4];
    for (int l = 0; l < 8; l++) r[l] = (a[0][l] + a[2][l]) + (a[1][l] + a[3][l]);
    for (int l = 0; l < 4; l++) t0[l] = r[l] + r[l + 4];
    float s = (t0[0] + t0[1]) + (t0[2] + t0[3]);
    for (int i = np; i < n; i++) s += w[i] * x[i];
    return s;
}

static float dot_f16(int n, const void *vw, const void *vx) {
    const qw_f16 *w = vw, *x = vx;
    float s = 0;
    for (int i = 0; i < n; i++) s += qw_f16_to_f32(w[i]) * qw_f16_to_f32(x[i]);
    return s;
}

static float dot_bf16(int n, const void *vw, const void *vx) {
    const qw_bf16 *w = vw, *x = vx;
    float s = 0;
    for (int i = 0; i < n; i++) s += qw_bf16_to_f32(w[i]) * qw_bf16_to_f32(x[i]);
    return s;
}

static float dot_q8_0(int n, const void *vw, const void *vx) {
    const block_q8_0 *x = vw, *y = vx;
    float sumf = 0;
    for (int ib = 0; ib < n / QK8_0; ib++) {
        int sumi = 0;
        for (int j = 0; j < QK8_0; j++) sumi += x[ib].qs[j] * y[ib].qs[j];
        sumf += sumi * (qw_f16_to_f32(x[ib].d) * qw_f16_to_f32(y[ib].d));
    }
    return sumf;
}

static float dot_iq4_nl(int n, const void *vw, const void *vx) {
    const block_iq4_nl *x = vw;
    const block_q8_0 *y = vx;
    float sumf = 0;
    for (int ib = 0; ib < n / QK4_NL; ib++) {
        const float d = qw_f16_to_f32(y[ib].d) * qw_f16_to_f32(x[ib].d);
        int s1 = 0, s2 = 0;
        for (int j = 0; j < QK4_NL / 2; j++) {
            s1 += y[ib].qs[j] * qw_kvalues_iq4nl[x[ib].qs[j] & 0xf];
            s2 += y[ib].qs[j + QK4_NL / 2] * qw_kvalues_iq4nl[x[ib].qs[j] >> 4];
        }
        sumf += d * (s1 + s2);
    }
    return sumf;
}

// unpack the 12-byte K-quant scales into 8 scales and 8 mins
static inline void unpack_k_scales(const uint8_t *s12, uint8_t *scales, uint8_t *mins) {
    static const uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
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

static float dot_q4_K(int n, const void *vw, const void *vx) {
    const block_q4_K *x = vw;
    const block_q8_K *y = vx;
    float sums[8] = {0}, sumf = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t scales[8], mins[8];
        unpack_k_scales(x[i].scales, scales, mins);
        int8_t a[QK_K];
        const uint8_t *q4 = x[i].qs;
        for (int j = 0; j < QK_K / 64; j++) {
            for (int l = 0; l < 32; l++) a[j * 64 + l] = (int8_t) (q4[l] & 0xF);
            for (int l = 0; l < 32; l++) a[j * 64 + 32 + l] = (int8_t) (q4[l] >> 4);
            q4 += 32;
        }
        int sumi = 0;
        for (int j = 0; j < QK_K / 16; j++) sumi += y[i].bsums[j] * mins[j / 2];
        int32_t aux32[8] = {0};
        const int8_t *q8 = y[i].qs;
        for (int j = 0; j < QK_K / 32; j++) {
            const int32_t scale = scales[j];
            for (int k = 0; k < 4; k++)
                for (int l = 0; l < 8; l++) aux32[l] += scale * (q8[k * 8 + l] * a[j * 32 + k * 8 + l]);
            q8 += 32;
        }
        const float d = qw_f16_to_f32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; l++) sums[l] += d * aux32[l];
        const float dmin = qw_f16_to_f32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

static float dot_q5_K(int n, const void *vw, const void *vx) {
    const block_q5_K *x = vw;
    const block_q8_K *y = vx;
    float sums[8] = {0}, sumf = 0;
    for (int i = 0; i < n / QK_K; i++) {
        uint8_t scales[8], mins[8];
        unpack_k_scales(x[i].scales, scales, mins);
        int8_t a[QK_K];
        const uint8_t *q4 = x[i].qs, *hm = x[i].qh;
        uint8_t m = 1;
        for (int j = 0; j < QK_K / 64; j++) {
            for (int l = 0; l < 32; l++) a[j * 64 + l] = (int8_t) ((q4[l] & 0xF) + (hm[l] & m ? 16 : 0));
            m <<= 1;
            for (int l = 0; l < 32; l++) a[j * 64 + 32 + l] = (int8_t) ((q4[l] >> 4) + (hm[l] & m ? 16 : 0));
            m <<= 1;
            q4 += 32;
        }
        int sumi = 0;
        for (int j = 0; j < QK_K / 16; j++) sumi += y[i].bsums[j] * mins[j / 2];
        int32_t aux32[8] = {0};
        const int8_t *q8 = y[i].qs;
        for (int j = 0; j < QK_K / 32; j++) {
            const int32_t scale = scales[j];
            for (int k = 0; k < 4; k++)
                for (int l = 0; l < 8; l++) aux32[l] += scale * (q8[k * 8 + l] * a[j * 32 + k * 8 + l]);
            q8 += 32;
        }
        const float d = qw_f16_to_f32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; l++) sums[l] += d * aux32[l];
        const float dmin = qw_f16_to_f32(x[i].dmin) * y[i].d;
        sumf -= dmin * sumi;
    }
    for (int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

static float dot_q6_K(int n, const void *vw, const void *vx) {
    const block_q6_K *x = vw;
    const block_q8_K *y = vx;
    float sums[8] = {0}, sumf = 0;
    for (int i = 0; i < n / QK_K; i++) {
        int8_t a[QK_K];
        const uint8_t *q4 = x[i].ql, *qh = x[i].qh;
        for (int j = 0; j < QK_K; j += 128) {
            for (int l = 0; l < 32; l++) {
                a[j + l + 0]  = (int8_t) ((q4[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                a[j + l + 32] = (int8_t) ((q4[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                a[j + l + 64] = (int8_t) ((q4[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                a[j + l + 96] = (int8_t) ((q4[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            }
            q4 += 64;
            qh += 32;
        }
        int32_t aux32[8] = {0};
        const int8_t *q8 = y[i].qs;
        for (int j = 0; j < QK_K / 16; j++) {
            const int scale = x[i].scales[j];
            for (int k = 0; k < 2; k++)
                for (int l = 0; l < 8; l++) aux32[l] += scale * (q8[k * 8 + l] * a[j * 16 + k * 8 + l]);
            q8 += 16;
        }
        const float d = qw_f16_to_f32(x[i].d) * y[i].d;
        for (int l = 0; l < 8; l++) sums[l] += d * aux32[l];
    }
    for (int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
}

static float dot_iq4_xs(int n, const void *vw, const void *vx) {
    const block_iq4_xs *x = vw;
    const block_q8_K *y = vx;
    float sumf = 0;
    for (int ibl = 0; ibl < n / QK_K; ibl++) {
        const float d4d8 = qw_f16_to_f32(x[ibl].d) * y[ibl].d;
        uint16_t h = x[ibl].scales_h;
        const uint8_t *qs = x[ibl].qs;
        const int8_t *q8 = y[ibl].qs;
        for (int ib = 0; ib < QK_K / 32; ib += 2) {
            const uint8_t ls1 = (x[ibl].scales_l[ib / 2] & 0xf) | ((h << 4) & 0x30);
            const uint8_t ls2 = (x[ibl].scales_l[ib / 2] >> 4) | ((h << 2) & 0x30);
            h >>= 4;
            const float d1 = d4d8 * (ls1 - 32), d2 = d4d8 * (ls2 - 32);
            int s1 = 0, s2 = 0;
            for (int j = 0; j < 16; j++) {
                s1 += q8[j] * qw_kvalues_iq4nl[qs[j] & 0xf];
                s2 += q8[j + 16] * qw_kvalues_iq4nl[qs[j] >> 4];
            }
            sumf += d1 * (s1 + s2);
            qs += 16; q8 += 32;
            s1 = s2 = 0;
            for (int j = 0; j < 16; j++) {
                s1 += q8[j] * qw_kvalues_iq4nl[qs[j] & 0xf];
                s2 += q8[j + 16] * qw_kvalues_iq4nl[qs[j] >> 4];
            }
            sumf += d2 * (s1 + s2);
            qs += 16; q8 += 32;
        }
    }
    return sumf;
}

// ---------------------------------------------------------------- dequantization

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

void qw_dequant_row(int type, const void *src, float *y, int n) {
    switch (type) {
    case QW_F32: memcpy(y, src, (size_t) n * 4); return;
    case QW_F16: for (int i = 0; i < n; i++) y[i] = qw_f16_to_f32(((const qw_f16 *) src)[i]); return;
    case QW_BF16: for (int i = 0; i < n; i++) y[i] = qw_bf16_to_f32(((const qw_bf16 *) src)[i]); return;
    case QW_Q8_0: {
        const block_q8_0 *x = src;
        for (int i = 0; i < n / QK8_0; i++) {
            const float d = qw_f16_to_f32(x[i].d);
            for (int j = 0; j < QK8_0; j++) *y++ = d * x[i].qs[j];
        }
        return;
    }
    case QW_IQ4_NL: {
        const block_iq4_nl *x = src;
        for (int i = 0; i < n / QK4_NL; i++) {
            const float d = qw_f16_to_f32(x[i].d);
            for (int j = 0; j < QK4_NL / 2; j++) {
                y[j] = d * qw_kvalues_iq4nl[x[i].qs[j] & 0xf];
                y[j + QK4_NL / 2] = d * qw_kvalues_iq4nl[x[i].qs[j] >> 4];
            }
            y += QK4_NL;
        }
        return;
    }
    case QW_Q5_K: {
        const block_q5_K *x = src;
        for (int i = 0; i < n / QK_K; i++) {
            const uint8_t *ql = x[i].qs, *qh = x[i].qh;
            const float d = qw_f16_to_f32(x[i].d), min = qw_f16_to_f32(x[i].dmin);
            int is = 0;
            uint8_t sc, m, u1 = 1, u2 = 2;
            for (int j = 0; j < QK_K; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
                ql += 32; is += 2; u1 <<= 2; u2 <<= 2;
            }
        }
        return;
    }
    case QW_Q4_K: {
        const block_q4_K *x = src;
        for (int i = 0; i < n / QK_K; i++) {
            const uint8_t *q = x[i].qs;
            const float d = qw_f16_to_f32(x[i].d), min = qw_f16_to_f32(x[i].dmin);
            int is = 0;
            uint8_t sc, m;
            for (int j = 0; j < QK_K; j += 64) {
                get_scale_min_k4(is + 0, x[i].scales, &sc, &m);
                const float d1 = d * sc, m1 = min * m;
                get_scale_min_k4(is + 1, x[i].scales, &sc, &m);
                const float d2 = d * sc, m2 = min * m;
                for (int l = 0; l < 32; l++) *y++ = d1 * (q[l] & 0xF) - m1;
                for (int l = 0; l < 32; l++) *y++ = d2 * (q[l] >> 4) - m2;
                q += 32; is += 2;
            }
        }
        return;
    }
    case QW_Q6_K: {
        const block_q6_K *x = src;
        for (int i = 0; i < n / QK_K; i++) {
            const float d = qw_f16_to_f32(x[i].d);
            const uint8_t *ql = x[i].ql, *qh = x[i].qh;
            const int8_t *sc = x[i].scales;
            for (int c = 0; c < QK_K; c += 128) {
                for (int l = 0; l < 32; l++) {
                    int is = l / 16;
                    const int8_t q1 = (int8_t) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0] = d * sc[is + 0] * q1;
                    y[l + 32] = d * sc[is + 2] * q2;
                    y[l + 64] = d * sc[is + 4] * q3;
                    y[l + 96] = d * sc[is + 6] * q4;
                }
                y += 128; ql += 64; qh += 32; sc += 8;
            }
        }
        return;
    }
    case QW_IQ4_XS: {
        const block_iq4_xs *x = src;
        for (int i = 0; i < n / QK_K; i++) {
            const uint8_t *qs = x[i].qs;
            const float d = qw_f16_to_f32(x[i].d);
            for (int ib = 0; ib < QK_K / 32; ib++) {
                const int ls = ((x[i].scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((x[i].scales_h >> 2 * ib) & 3) << 4);
                const float dl = d * (ls - 32);
                for (int j = 0; j < 16; j++) {
                    y[j] = dl * qw_kvalues_iq4nl[qs[j] & 0xf];
                    y[j + 16] = dl * qw_kvalues_iq4nl[qs[j] >> 4];
                }
                y += 32; qs += 16;
            }
        }
        return;
    }
    }
    QW_DIE("dequant: unsupported type %d", type);
}

static void silu_scalar(int n, float *y, const float *x);
static void sigmoid_scalar(int n, float *y, const float *x);
static void swiglu_scalar(int n, float *y, const float *x, const float *g);
static double softmax_exp_scalar(int n, float *y, const float *x, float max);
static void axpy_f16_scalar(int n, float *y, const qw_f16 *x, float a) {
    for (int i = 0; i < n; i++) y[i] = qw_fmaf(a, qw_f16_to_f32(x[i]), y[i]);
}

void qw_kernels_init_scalar(qw_kernels *k) {
    memset(k, 0, sizeof(*k));
    k->silu = silu_scalar;
    k->sigmoid = sigmoid_scalar;
    k->swiglu = swiglu_scalar;
    k->softmax_exp = softmax_exp_scalar;
    k->axpy_f16 = axpy_f16_scalar;
    k->name = "scalar";
    k->dot[QW_F32] = dot_f32;
    k->dot[QW_F16] = dot_f16;
    k->dot[QW_BF16] = dot_bf16;
    k->dot[QW_Q8_0] = dot_q8_0;
    k->dot[QW_IQ4_NL] = dot_iq4_nl;
    k->dot[QW_Q4_K] = dot_q4_K;
    k->dot[QW_Q5_K] = dot_q5_K;
    k->dot[QW_Q6_K] = dot_q6_K;
    k->dot[QW_IQ4_XS] = dot_iq4_xs;
    k->quantize_q8_0 = quantize_q8_0_scalar;
    k->quantize_q8_K = quantize_q8_K_scalar;
}

// ---------------------------------------------------------------- elementwise (ggml numerics)
// Scalar port of ggml_v_expf (ARM optimized-routines exp, as used by ggml's AVX2 path). Every
// operation is single-precision with explicit fmaf, so it matches the vector version bit for bit.
static inline float bits_f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static inline uint32_t f_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

float qw_ggml_expf(float x) {
    const float r = 0x1.8p23f;
    const float z = qw_fmaf(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = qw_fmaf(-n, 0x1.7f7d1cp-20f, qw_fmaf(-n, 0x1.62e4p-1f, x));
    const uint32_t e = f_bits(z) << 23;
    const float k = bits_f(e + f_bits(1.0f));
    const int c = fabsf(n) > 126.0f;
    const float u = b * b;
    const float j = qw_fmaf(qw_fmaf(qw_fmaf(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u, qw_fmaf(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)), u, 0x1.ffffecp-1f * b);
    if (!c) return qw_fmaf(j, k, k);
    const uint32_t g = n <= 0.0f ? 0x82000000u : 0u;
    const float s1 = bits_f(g + 0x7f000000u);
    const float s2 = bits_f(e - g);
    if (fabsf(n) > 192.0f) return s1 * s1;
    return qw_fmaf(s2, j, s2) * s1;
}

static void silu_scalar(int n, float *y, const float *x) {
    // ggml handles whole groups of 8 with the vector exp, the rest with libm
    const int nv = n & ~7;
    for (int i = 0; i < nv; i++) y[i] = x[i] / (1.0f + qw_ggml_expf(0.0f - x[i]));
    for (int i = nv; i < n; i++) y[i] = x[i] / (1.0f + expf(-x[i]));
}

// the vector exp in whole groups of 8, libm for the rest (as silu): libm's expf is slow on some C
// libraries (MinGW's: ~50 ns), and the hyper-connection gates take ~8000 sigmoids per token per mixer
static void sigmoid_scalar(int n, float *y, const float *x) {
    const int nv = n & ~7;
    for (int i = 0; i < nv; i++) y[i] = 1.0f / (1.0f + qw_ggml_expf(0.0f - x[i]));
    for (int i = nv; i < n; i++) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

static void swiglu_scalar(int n, float *y, const float *x, const float *g) {
    const int nv = n & ~7;
    for (int i = 0; i < nv; i++) y[i] = (x[i] / (1.0f + qw_ggml_expf(0.0f - x[i]))) * g[i];
    for (int i = nv; i < n; i++) y[i] = (x[i] / (1.0f + expf(-x[i]))) * g[i];
}

static double softmax_exp_scalar(int n, float *y, const float *x, float max) {
    double sum = 0;
    int i = 0;
    for (; i + 7 < n; i += 8) {
        float v[8];
        for (int k = 0; k < 8; k++) y[i + k] = v[k] = qw_ggml_expf(x[i + k] - max);
        // same reduction tree as ggml: (hi + lo) halves, then pairs, then the last two
        float a[4];
        for (int k = 0; k < 4; k++) a[k] = v[k + 4] + v[k];
        const float b0 = a[0] + a[2], b1 = a[1] + a[3];
        sum += (double) (b0 + b1);
    }
    for (; i < n; i++) { y[i] = expf(x[i] - max); sum += (double) y[i]; }
    return sum;
}
