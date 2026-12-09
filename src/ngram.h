// PLE n-gram table: hashing and row fetch.
#ifndef QW_NGRAM_H
#define QW_NGRAM_H

#include "model.h"

typedef struct qw_ngram qw_ngram;

typedef struct {
    int    direct;         // 0 = mmap, 1 = direct 4 KB page reads, LRU cache of rows
    size_t cache_bytes;    // direct mode: row cache size
} qw_ngram_params;

typedef struct { uint64_t lookups, hits, misses, pages_read; double time_s; int pages; } qw_ngram_stats;   // pages = cached rows

qw_ngram *qw_ngram_open(qw_model *m, qw_ngram_params p);
void qw_ngram_close(qw_ngram *g);

// The rows token t gathers, given t and its predecessors (prev[0] = 1 back, prev[1] = 2 back;
// -1 = before the sequence start). Writes hp->ple_heads row indices.
void qw_ngram_hash(const qw_hparams *hp, int32_t tok, const int32_t *prev, uint32_t *rows);

// Fetch and dequantize n rows into out (n * dim floats).
void qw_ngram_fetch(qw_ngram *g, const uint32_t *rows, int n, float *out);

qw_ngram_stats qw_ngram_get_stats(qw_ngram *g);

#endif
