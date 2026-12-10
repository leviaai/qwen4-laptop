// Shared basics: types, fp16/bf16 conversion, error helpers.
#ifndef QW_COMMON_H
#define QW_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QW_MIN(a, b) ((a) < (b) ? (a) : (b))
#define QW_MAX(a, b) ((a) > (b) ? (a) : (b))

#define QW_DIE(...) do { fprintf(stderr, "qwen4: " __VA_ARGS__); fprintf(stderr, "\n"); exit(1); } while (0)
#define QW_ASSERT(c) do { if (!(c)) QW_DIE("assertion failed: %s (%s:%d)", #c, __FILE__, __LINE__); } while (0)

typedef uint16_t qw_f16;
typedef uint16_t qw_bf16;

static inline float qw_f16_to_f32(qw_f16 h) {
    const uint32_t w = (uint32_t) h << 16;
    const uint32_t sign = w & 0x80000000u;
    const uint32_t two_w = w + w;
    const uint32_t exp_offset = 0xE0u << 23;
    union { uint32_t u; float f; } a, b, r;
    a.u = (two_w >> 4) + exp_offset;
    const float exp_scale = 0x1.0p-112f;
    float normalized = a.f * exp_scale;
    b.u = (two_w >> 17) | (126u << 23);
    float denormalized = b.f - 0.5f;
    const uint32_t denorm_cutoff = 1u << 27;
    union { float f; uint32_t u; } n = { normalized }, d = { denormalized };
    r.u = sign | (two_w < denorm_cutoff ? d.u : n.u);
    return r.f;
}

static inline qw_f16 qw_f32_to_f16(float f) {
    const float scale_to_inf = 0x1.0p+112f;
    const float scale_to_zero = 0x1.0p-110f;
    union { float f; uint32_t u; } in = { f };
    float base = (f < 0 ? -f : f) * scale_to_inf * scale_to_zero;
    const uint32_t w = in.u;
    const uint32_t shl1_w = w + w;
    const uint32_t sign = w & 0x80000000u;
    uint32_t bias = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) bias = 0x71000000u;
    union { uint32_t u; float f; } bb = { (bias >> 1) + 0x07800000u };
    base = bb.f + base;
    union { float f; uint32_t u; } bits = { base };
    const uint32_t exp_bits = (bits.u >> 13) & 0x00007C00u;
    const uint32_t mantissa_bits = bits.u & 0x00000FFFu;
    const uint32_t nonsign = exp_bits + mantissa_bits;
    return (qw_f16) ((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

static inline float qw_bf16_to_f32(qw_bf16 h) {
    union { uint32_t u; float f; } r = { (uint32_t) h << 16 };
    return r.f;
}

static inline qw_bf16 qw_f32_to_bf16(float s) {
    union { float f; uint32_t u; } u = { s };
    if ((u.u & 0x7fffffff) > 0x7f800000) return (qw_bf16) ((u.u >> 16) | 64);
    return (qw_bf16) ((u.u + (0x7fff + ((u.u >> 16) & 1))) >> 16);
}

void *qw_alloc(size_t n);           // 4 KB aligned (O_DIRECT-ready), zeroed, dies on failure; counted against the RAM budget
void  qw_free(void *p);
size_t qw_allocated_bytes(void);
double qw_time(void);               // seconds, monotonic

#endif
