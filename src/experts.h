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
    uint64_t hits, misses, prefetch_issued, prefetch_used, bytes_read, warm_issued;
    double   wait_s;
    int      slots;
} qw_experts_stats;

qw_experts *qw_experts_open(qw_model *m, qw_experts_params p);
// RAM direct mode takes on top of cache_bytes (the bypass ring and alignment), for the model's blob size
size_t qw_experts_ring_bytes(const qw_model *m);
void qw_experts_close(qw_experts *x);

// Start loading the given experts of a layer (those not cached). Non-blocking.
void qw_experts_request(qw_experts *x, int layer, const int *ids, int n);
// The same for an MTP verify pass: only the first n_counted entries (the certain token) raise their
// experts' use counts now. The draft tokens' uses count at qw_experts_commit, and only for drafts that
// were accepted: a rejected draft's experts are read (the verify needs them) but stay cold, so they are
// the first to be evicted instead of pushing out experts the text really uses.
void qw_experts_request_spec(qw_experts *x, int layer, const int *ids, int n, int n_counted);
// After a verify pass: count the held uses of tokens 0..n_tokens-1 (entries token * n_used + k); drop the rest.
void qw_experts_commit(qw_experts *x, int n_tokens);
float qw_experts_count(qw_experts *x, int layer, int id);   // a use count (tests)
// Hint: these will probably be needed soon (lower priority than requests; may be dropped).
void qw_experts_prefetch(qw_experts *x, int layer, const int *ids, int n);
// Pointer to an expert blob; blocks until it is in RAM. The blob stays valid until
// qw_experts_release(x, layer) is called.
const uint8_t *qw_experts_get(qw_experts *x, int layer, int id);
// Like get, but returns NULL instead of blocking if the blob is not ready yet.
const uint8_t *qw_experts_try(qw_experts *x, int layer, int id);
void qw_experts_release(qw_experts *x, int layer);

// Prefill streaming. cached: is the expert in RAM now. request_bypass: pin the given experts; misses
// load (in the order given) into the bypass ring, never evicting cached experts; at most
// bypass_free() misses may be requested at a time. unpin: release one expert pinned this way.
int  qw_experts_cached(qw_experts *x, int layer, int id);
int  qw_experts_direct(const qw_experts *x);       // 1: experts stream from the SSD (direct mode)
int  qw_experts_bypass_free(qw_experts *x);
void qw_experts_request_bypass(qw_experts *x, int layer, const int *ids, int n);
void qw_experts_unpin(qw_experts *x, int layer, int id);

// Warm start: save the hottest experts (up to the cache size) at exit; reload them at startup in file
// order at the lowest I/O priority. Return the number of experts written / queued.
int qw_experts_save_hot(qw_experts *x, const char *path);
int qw_experts_warm(qw_experts *x, const char *path);

qw_experts_stats qw_experts_get_stats(qw_experts *x);
void qw_experts_reset_stats(qw_experts *x);

#endif
