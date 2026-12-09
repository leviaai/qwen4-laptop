#ifndef QW_SAMPLER_H
#define QW_SAMPLER_H
#include <stdint.h>

typedef struct {
    float temperature;     // 0 = greedy
    int   top_k;           // 0 = off
    float top_p;           // 1 = off
    float min_p;           // 0 = off
    float repeat_penalty;  // 1 = off
    float presence_penalty;// 0 = off
    int   repeat_last_n;
    uint64_t seed;
} qw_sampler_params;

typedef struct qw_sampler qw_sampler;

qw_sampler *qw_sampler_new(qw_sampler_params p, int n_vocab);
void qw_sampler_free(qw_sampler *s);
void qw_sampler_accept(qw_sampler *s, int32_t tok);       // record a generated or prompt token
int32_t qw_sampler_sample(qw_sampler *s, float *logits);  // logits may be modified
int32_t qw_argmax(const float *logits, int n);

#endif
