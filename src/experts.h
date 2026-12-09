// Expert manager: where routed-expert weights come from.
//   mmap mode:   experts.bin is memory-mapped; the OS page cache decides what stays in RAM (M3).
//   direct mode: a fixed pool of RAM slots filled by direct (O_DIRECT) reads, with a frequency-based
//                cache policy, pinning and prefetch (M4/M6). The RAM budget is exact.
#ifndef QW_EXPERTS_H
#define QW_EXPERTS_H

#include "model.h"

typedef struct qw_experts qw_experts;

typedef struct {
    int    direct;          // 0 = mmap, 1 = direct reads into a slot cache
    size_t cache_bytes;     // direct mode: RAM for expert slots
    int    io_threads;      // direct mode: reader threads
    int    queue_depth;     // direct mode: reads in flight per thread (pread pool: 1)
    double io_limit;        // bytes/s cap for --io-limit (0 = none)
} qw_experts_params;

typedef struct {
    uint64_t hits, misses, prefetch_issued, prefetch_used, bytes_read;
    double   wait_s;
    int      slots;
} qw_experts_stats;

qw_experts *qw_experts_open(qw_model *m, qw_experts_params p);
void qw_experts_close(qw_experts *x);

// Start loading the given experts of a layer (those not cached). Non-blocking.
void qw_experts_request(qw_experts *x, int layer, const int *ids, int n);
// Hint: these will probably be needed soon (lower priority than requests; may be dropped).
void qw_experts_prefetch(qw_experts *x, int layer, const int *ids, int n);
// Pointer to an expert blob; blocks until it is in RAM. The blob stays valid until
// qw_experts_release(x, layer) is called.
const uint8_t *qw_experts_get(qw_experts *x, int layer, int id);
// Like get, but returns NULL instead of blocking if the blob is not ready yet.
const uint8_t *qw_experts_try(qw_experts *x, int layer, int id);
void qw_experts_release(qw_experts *x, int layer);

qw_experts_stats qw_experts_get_stats(qw_experts *x);
void qw_experts_reset_stats(qw_experts *x);

#endif
