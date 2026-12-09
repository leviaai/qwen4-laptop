// Block layouts of the llama.cpp quantization formats the model uses (byte-identical to ggml).
#ifndef QW_QUANTS_H
#define QW_QUANTS_H

#include "common.h"

// type ids follow ggml's numbering so the manifest's names map directly
enum qw_type {
    QW_F32 = 0, QW_F16 = 1, QW_Q8_0 = 8, QW_Q4_K = 12, QW_Q5_K = 13, QW_Q6_K = 14,
    QW_Q8_K = 15, QW_IQ4_NL = 20, QW_IQ4_XS = 23, QW_BF16 = 30, QW_NTYPES = 31,
};

#define QK_K 256
#define QK8_0 32
#define QK4_NL 32

typedef struct { qw_f16 d; int8_t qs[QK8_0]; } block_q8_0;                                   // 34 B
typedef struct { qw_f16 d, dmin; uint8_t scales[12]; uint8_t qs[QK_K/2]; } block_q4_K;       // 144 B
typedef struct { qw_f16 d, dmin; uint8_t scales[12]; uint8_t qh[QK_K/8]; uint8_t qs[QK_K/2]; } block_q5_K; // 176 B
typedef struct { uint8_t ql[QK_K/2]; uint8_t qh[QK_K/4]; int8_t scales[QK_K/16]; qw_f16 d; } block_q6_K; // 210 B
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K/16]; } block_q8_K;            // 292 B
typedef struct { qw_f16 d; uint8_t qs[QK4_NL/2]; } block_iq4_nl;                             // 18 B
typedef struct { qw_f16 d; uint16_t scales_h; uint8_t scales_l[QK_K/64]; uint8_t qs[QK_K/2]; } block_iq4_xs; // 136 B

extern const int8_t qw_kvalues_iq4nl[16];

// elements per block and bytes per block
int    qw_type_block(int type);
size_t qw_type_bytes(int type);
size_t qw_row_bytes(int type, int n);
int    qw_type_from_name(const char *name);   // -1 if unknown
const char *qw_type_name(int type);
// activation format each weight type's dot product takes (llama.cpp's vec_dot_type)
int    qw_vec_dot_type(int type);

#endif
