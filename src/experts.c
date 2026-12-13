// Expert manager. See experts.h.
//
// Direct mode cache policy (spec "Cache policy"):
//  - every (layer, expert) has a use count; all counts are halved every AGE_TOKENS tokens (ageing).
//  - a miss loads into a free slot, or evicts the cached expert with the lowest count. (The spec's rule
//    that a cold expert never evicts a frequently used one, i.e. the miss goes to the transient ring
//    unless its count is higher, froze the cache: replayed on a recorded 1000-token trace it gave 80.6%
//    hits against 82.6% without it; Belady's optimum is 88.4%. Prefetches still follow that rule.)
//  - the transient ring holds misses that find every slot pinned, and prefill streaming.
//  - warm start (qw_experts_warm) preloads the last run's hot experts with a count of 0: they are free hits
//    if the new text uses them, and the first to go if it does not. Restoring the saved counts kept a
//    previous topic's experts in the cache while the new ones evicted each other: after a chat, the bench
//    ran at 64% hits and 4.6-4.7 tok/s against 80% and 6.0-6.3 (laptop, 8G; PROGRESS.md, 11 Dec).
//  - experts used by the current layer are pinned until qw_experts_release().
//  - one blob (gate|up|down) is one direct read.
//  - slots come in size classes, one per distinct blob size (layers mix quant types: 1.75 to 2.2 MB
//    here), with the same number of slots per layer; a miss evicts within its layer's class. One
//    slot size for all (the largest) wasted ~14% of the cache on this model.
#include <math.h>
#include "experts.h"
#include "platform.h"

#define AGE_TOKENS 64
#define TRANSIENT_SLOTS 48   // bypass ring: prefill streaming (2 x 24), and misses when every slot is pinned
#define MAX_JOBS 4096
#define MAX_CLS 8            // distinct blob sizes (more fall back to the next larger class)

enum { S_EMPTY, S_LOADING, S_READY };

typedef struct {
    int key;          // layer * n_expert + id, -1 if empty
    int state;
    int pins;
    int transient;
    int prefetched;   // loaded by a prefetch and not used yet
} slot;

typedef struct { int slot; int64_t off; size_t size; int prio; } job;

struct qw_experts {
    qw_model *m;
    qw_experts_params p;
    int n_layers, n_expert;
    // mmap mode
    const uint8_t *map;
    size_t map_size;
    // direct mode
    qw_file *f;
    size_t blob_max;
    int n_slots, n_cached;            // n_slots = n_cached + TRANSIENT_SLOTS
    uint8_t *mem;
    slot *slots;
    size_t *slot_off;                  // slot -> offset in mem (4 KB aligned)
    int n_cls, cls_first[MAX_CLS + 1]; // cached slots of class c: [cls_first[c], cls_first[c + 1])
    int layer_cls[QW_MAX_LAYERS];
    int *where;                        // key -> slot or -1
    float *count;                      // key -> use count (aged)
    int transient_next;
    int *pinned[QW_MAX_LAYERS];        // keys pinned per layer
    // MTP verify: uses by draft tokens, counted only when qw_experts_commit keeps their token
    int *pend[QW_MAX_LAYERS];          // [n_pend] entry index (token * n_used + k) << 16 | expert id
    int n_pend[QW_MAX_LAYERS];
    int n_pinned[QW_MAX_LAYERS];
    int pin_cap;                       // entries in each pinned list
    uint64_t uses_since_age;
    // io
    qw_mutex *mu;
    qw_cond *cv_job, *cv_done;
    job jobs[MAX_JOBS];
    int job_head, job_count;
    qw_thread **io;
    int stop;
    double io_next_free;               // --io-limit token bucket
    qw_experts_stats st;
};

static inline uint8_t *slot_mem(qw_experts *x, int s) { return x->mem + x->slot_off[s]; }

static void io_main(void *arg) {
    qw_experts *x = arg;
    for (;;) {
        qw_mutex_lock(x->mu);
        while (!x->job_count && !x->stop) qw_cond_wait(x->cv_job, x->mu);
        if (x->stop) { qw_mutex_unlock(x->mu); return; }
        // highest priority first (requests before prefetches), FIFO within a priority
        int best = -1;
        for (int i = 0; i < x->job_count; i++) {
            int k = (x->job_head + i) % MAX_JOBS;
            if (best < 0 || x->jobs[k].prio > x->jobs[best].prio) best = k;
        }
        job j = x->jobs[best];
        // remove best: move the head job into its place
        x->jobs[best] = x->jobs[x->job_head];
        x->job_head = (x->job_head + 1) % MAX_JOBS;
        x->job_count--;
        double wait_until = 0;
        if (x->p.io_limit > 0) {
            double now = qw_time();
            if (x->io_next_free < now) x->io_next_free = now;
            wait_until = x->io_next_free;
            x->io_next_free += (double) j.size / x->p.io_limit;
        }
        qw_mutex_unlock(x->mu);

        // throttle by sleeping: spinning here would take CPU from the compute threads and skew the
        // simulated slow-disk numbers
        if (wait_until > 0) qw_sleep_until(wait_until);
        if (qw_file_read(x->f, slot_mem(x, j.slot), j.size, j.off)) QW_DIE("expert read failed at offset %lld", (long long) j.off);

        qw_mutex_lock(x->mu);
        x->slots[j.slot].state = S_READY;
        x->st.bytes_read += j.size;
        qw_cond_broadcast(x->cv_done);
        qw_mutex_unlock(x->mu);
    }
}

static size_t blob_max_of(const qw_model *m) {
    size_t b = 0;
    for (int il = 0; il < m->hp.n_layer_all; il++) b = QW_MAX(b, m->layers[il].ex_blob);
    return b;
}

// the bypass ring: what direct mode needs besides cache_bytes
size_t qw_experts_ring_bytes(const qw_model *m) { return (size_t) TRANSIENT_SLOTS * blob_max_of(m); }

qw_experts *qw_experts_open(qw_model *m, qw_experts_params p) {
    qw_experts *x = calloc(1, sizeof *x);
    x->m = m;
    x->p = p;
    x->n_layers = m->hp.n_layer_all;
    x->n_expert = m->hp.n_expert;
    char path[1200];
    snprintf(path, sizeof path, "%s/experts.bin", m->dir);
    if (!p.direct) {
        x->map = qw_mmap(path, &x->map_size);
        if (!x->map) QW_DIE("cannot map %s", path);
        return x;
    }
    x->f = qw_file_open(path, 1);
    if (!x->f) QW_DIE("cannot open %s", path);
    x->blob_max = blob_max_of(m);
    // size classes: the distinct blob sizes (rounded up to 4 KB), ascending; each layer in the smallest
    // class that holds its blobs
    size_t cls_size[MAX_CLS];
    int cls_layers[MAX_CLS] = { 0 };
    x->n_cls = 0;
    for (int il = 0; il < x->n_layers; il++) {
        const size_t b = (m->layers[il].ex_blob + 4095) & ~(size_t) 4095;
        int c = 0;
        while (c < x->n_cls && cls_size[c] != b) c++;
        if (c == x->n_cls) {
            if (x->n_cls == MAX_CLS) {   // too many sizes: share the smallest class at least as big
                int best = -1;
                for (int k = 0; k < x->n_cls; k++) if (cls_size[k] >= b && (best < 0 || cls_size[k] < cls_size[best])) best = k;
                if (best < 0) { best = 0; for (int k = 1; k < x->n_cls; k++) if (cls_size[k] > cls_size[best]) best = k; cls_size[best] = b; }
                c = best;
            } else cls_size[x->n_cls++] = b;
        }
        x->layer_cls[il] = c;
        cls_layers[c]++;
    }
    // the same number of slots for every layer: per_layer * sum of the layers' class sizes <= cache_bytes
    size_t row = 0;
    for (int c = 0; c < x->n_cls; c++) row += (size_t) cls_layers[c] * cls_size[c];
    const size_t per_layer = row ? p.cache_bytes / row : 0;
    if (per_layer * (size_t) x->n_layers > (size_t) (1 << 30)) QW_DIE("expert cache size out of range (%zu bytes)", p.cache_bytes);
    x->n_cached = 0;
    for (int c = 0; c < x->n_cls; c++) { x->cls_first[c] = x->n_cached; x->n_cached += (int) per_layer * cls_layers[c]; }
    x->cls_first[x->n_cls] = x->n_cached;
    x->n_slots = x->n_cached + TRANSIENT_SLOTS;
    x->slot_off = malloc(sizeof(size_t) * (size_t) x->n_slots);
    size_t off = 0;
    for (int c = 0; c < x->n_cls; c++)
        for (int s = x->cls_first[c]; s < x->cls_first[c + 1]; s++) { x->slot_off[s] = off; off += cls_size[c]; }
    for (int s = x->n_cached; s < x->n_slots; s++) { x->slot_off[s] = off; off += x->blob_max; }   // the ring takes any blob
    // slot memory must be 4 KB aligned for O_DIRECT (every class size is a 4 KB multiple): qw_alloc is
    x->mem = qw_alloc(off);
    QW_ASSERT(((uintptr_t) x->mem & 4095) == 0);
    x->slots = calloc((size_t) x->n_slots, sizeof(slot));
    for (int s = 0; s < x->n_slots; s++) { x->slots[s].key = -1; x->slots[s].transient = s >= x->n_cached; }
    const int nkeys = x->n_layers * x->n_expert;
    x->where = malloc(sizeof(int) * (size_t) nkeys);
    x->count = calloc((size_t) nkeys, sizeof(float));
    for (int k = 0; k < nkeys; k++) x->where[k] = -1;
    // a decode request is at most (QW_STREAM_MIN_T - 1) tokens x n_used experts, each pinned once per use
    x->pin_cap = x->n_expert * 4;
    for (int il = 0; il < x->n_layers; il++) x->pinned[il] = malloc(sizeof(int) * (size_t) x->pin_cap);
    for (int il = 0; il < x->n_layers; il++) x->pend[il] = malloc(sizeof(int) * (size_t) x->pin_cap);
    x->mu = qw_mutex_new();
    x->cv_job = qw_cond_new();
    x->cv_done = qw_cond_new();
    int nt = QW_MAX(1, p.io_threads);
    x->io = calloc((size_t) nt, sizeof(qw_thread *));
    for (int i = 0; i < nt; i++) x->io[i] = qw_thread_start(io_main, x);
    x->st.slots = x->n_cached;
    return x;
}

void qw_experts_close(qw_experts *x) {
    if (!x) return;
    if (x->map) qw_munmap(x->map, x->map_size);
    if (x->f) {
        qw_mutex_lock(x->mu);
        x->stop = 1;
        qw_cond_broadcast(x->cv_job);
        qw_mutex_unlock(x->mu);
        for (int i = 0; i < QW_MAX(1, x->p.io_threads); i++) qw_thread_join(x->io[i]);
        qw_file_close(x->f);
        qw_free(x->mem);
        free(x->slots); free(x->slot_off); free(x->where); free(x->count); free(x->io);
        for (int il = 0; il < x->n_layers; il++) { free(x->pinned[il]); free(x->pend[il]); }
        qw_mutex_free(x->mu);
        qw_cond_free(x->cv_job);
        qw_cond_free(x->cv_done);
    }
    free(x);
}

static inline int key_of(qw_experts *x, int layer, int id) { return layer * x->n_expert + id; }

// pick a slot for key (caller holds the lock). returns -1 if none (prefetch only)
static int pick_slot(qw_experts *x, int key, int for_prefetch) {
    // a free cache slot of the layer's size class
    int victim = -1;
    float vcount = INFINITY;
    const int c = x->layer_cls[key / x->n_expert];
    for (int s = x->cls_first[c]; s < x->cls_first[c + 1]; s++) {
        slot *sl = &x->slots[s];
        if (sl->key < 0) return s;
        if (sl->pins || sl->state == S_LOADING) continue;
        // an unused prefetch is cheap to drop
        float c = sl->prefetched ? -1.0f : x->count[sl->key];
        if (c < vcount) { vcount = c; victim = s; }
    }
    // a request always takes the coldest slot: letting it in only when it was used more often than the
    // coldest (as prefetches still are) froze the cache, ~9% more misses on a recorded 1000-token trace
    if (victim >= 0 && (!for_prefetch || vcount < x->count[key])) return victim;
    if (for_prefetch) return -1;
    // transient ring
    for (int tries = 0; tries < TRANSIENT_SLOTS; tries++) {
        int s = x->n_cached + x->transient_next;
        x->transient_next = (x->transient_next + 1) % TRANSIENT_SLOTS;
        if (!x->slots[s].pins && x->slots[s].state != S_LOADING) return s;
    }
    if (victim >= 0) return victim;   // everything transient is busy: fall back to the coldest cached one
    QW_DIE("expert cache: no free slot (cache too small for one layer?)");
}

// prio 1: request, 0: prefetch, -1: startup warm-up
static void start_load(qw_experts *x, int layer, int id, int prio) {
    const int key = key_of(x, layer, id);
    if (x->where[key] >= 0) return;
    int s = pick_slot(x, key, prio <= 0);
    if (s < 0) return;
    slot *sl = &x->slots[s];
    if (sl->key >= 0) x->where[sl->key] = -1;
    sl->key = key;
    sl->state = S_LOADING;
    sl->prefetched = prio == 0;   // warm-up loads (-1) are kept like normal ones
    x->where[key] = s;
    if (x->job_count >= MAX_JOBS) QW_DIE("expert io queue overflow");
    const qw_layer *L = &x->m->layers[layer];
    job *j = &x->jobs[(x->job_head + x->job_count) % MAX_JOBS];
    j->slot = s;
    j->off = L->ex_offset + (int64_t) id * (int64_t) L->ex_blob;
    j->size = L->ex_blob;
    j->prio = prio;
    x->job_count++;
    if (prio == 0) x->st.prefetch_issued++;
    if (prio < 0) x->st.warm_issued++;
    qw_cond_broadcast(x->cv_job);
}

// a queued prefetch or warm-up load that is now needed moves up to request priority (lock held)
static void bump(qw_experts *x, int s) {
    if (x->slots[s].state != S_LOADING) return;
    for (int i = 0; i < x->job_count; i++) {
        job *j = &x->jobs[(x->job_head + i) % MAX_JOBS];
        if (j->slot == s && j->prio < 1) { j->prio = 1; return; }
    }
}

static void age_counts(qw_experts *x) {
    const int nkeys = x->n_layers * x->n_expert;
    for (int k = 0; k < nkeys; k++) x->count[k] *= 0.5f;
}

// n_counted: the first entries raise their expert's use count now; the rest (MTP draft tokens) wait for
// qw_experts_commit
static void request(qw_experts *x, int layer, const int *ids, int n, int n_counted) {
    if (x->map) return;
    if (n > x->pin_cap) QW_DIE("expert request too large for layer %d (%d entries)", layer, n);
    qw_mutex_lock(x->mu);
    x->n_pend[layer] = 0;
    for (int i = 0; i < n; i++) {
        const int key = key_of(x, layer, ids[i]);
        if (i < n_counted) x->count[key] += 1.0f;
        else x->pend[layer][x->n_pend[layer]++] = i << 16 | ids[i];
        int s = x->where[key];
        // an MTP verify asks for T tokens x U experts at once, and tokens often share experts: hits and
        // misses count each expert once per request, decided by its first use (a repeat finds the slot
        // its first use assigned, so s >= 0 then)
        int repeat = 0;
        for (int j = 0; j < i && !repeat; j++) repeat = ids[j] == ids[i];
        if (s < 0) {
            x->st.misses++;
            start_load(x, layer, ids[i], 1);
            s = x->where[key];
        } else if (!repeat) {
            x->st.hits++;
            if (x->slots[s].prefetched) { x->slots[s].prefetched = 0; x->st.prefetch_used++; }
            bump(x, s);
        }
        // pinned once per use: release unpins once per entry of the pinned list
        if (x->n_pinned[layer] >= x->pin_cap) QW_DIE("expert request too large for layer %d (release the layer first)", layer);
        x->slots[s].pins++;
        x->pinned[layer][x->n_pinned[layer]++] = key;
    }
    if (++x->uses_since_age >= (uint64_t) AGE_TOKENS * (uint64_t) x->m->hp.n_layer) {
        age_counts(x);
        x->uses_since_age = 0;
    }
    qw_mutex_unlock(x->mu);
}

void qw_experts_request(qw_experts *x, int layer, const int *ids, int n) { request(x, layer, ids, n, n); }

void qw_experts_request_spec(qw_experts *x, int layer, const int *ids, int n, int n_counted) {
    request(x, layer, ids, n, QW_MIN(n, n_counted));
}

void qw_experts_commit(qw_experts *x, int n_tokens) {
    if (x->map) return;
    const int lim = n_tokens * x->m->hp.n_expert_used;   // entries of the kept tokens
    qw_mutex_lock(x->mu);
    for (int il = 0; il < x->n_layers; il++) {
        for (int i = 0; i < x->n_pend[il]; i++)
            if ((x->pend[il][i] >> 16) < lim) x->count[key_of(x, il, x->pend[il][i] & 0xffff)] += 1.0f;
        x->n_pend[il] = 0;
    }
    qw_mutex_unlock(x->mu);
}

float qw_experts_count(qw_experts *x, int layer, int id) {
    if (x->map) return 0;
    qw_mutex_lock(x->mu);
    const float c = x->count[key_of(x, layer, id)];
    qw_mutex_unlock(x->mu);
    return c;
}

void qw_experts_prefetch(qw_experts *x, int layer, const int *ids, int n) {
    if (x->map) return;
    qw_mutex_lock(x->mu);
    for (int i = 0; i < n; i++) start_load(x, layer, ids[i], 0);
    qw_mutex_unlock(x->mu);
}

static const uint8_t *map_blob(qw_experts *x, int layer, int id) {
    const qw_layer *L = &x->m->layers[layer];
    return x->map + L->ex_offset + (size_t) id * L->ex_blob;
}

const uint8_t *qw_experts_try(qw_experts *x, int layer, int id) {
    if (x->map) return map_blob(x, layer, id);
    qw_mutex_lock(x->mu);
    int s = x->where[key_of(x, layer, id)];
    const uint8_t *r = s >= 0 && x->slots[s].state == S_READY ? slot_mem(x, s) : NULL;
    qw_mutex_unlock(x->mu);
    return r;
}

const uint8_t *qw_experts_get(qw_experts *x, int layer, int id) {
    if (x->map) return map_blob(x, layer, id);
    const int key = key_of(x, layer, id);
    qw_mutex_lock(x->mu);
    int s = x->where[key];
    if (s < 0) QW_DIE("expert %d/%d used without a request", layer, id);
    if (x->slots[s].state != S_READY) {
        double t0 = qw_time();
        while (x->slots[s].state != S_READY) qw_cond_wait(x->cv_done, x->mu);
        x->st.wait_s += qw_time() - t0;
    }
    qw_mutex_unlock(x->mu);
    return slot_mem(x, s);
}

void qw_experts_release(qw_experts *x, int layer) {
    if (x->map) return;
    qw_mutex_lock(x->mu);
    for (int i = 0; i < x->n_pinned[layer]; i++) {
        int s = x->where[x->pinned[layer][i]];
        if (s >= 0 && x->slots[s].pins > 0) x->slots[s].pins--;
    }
    x->n_pinned[layer] = 0;
    qw_mutex_unlock(x->mu);
}

// ---- prefill streaming: cached experts run at once; misses go through the bypass ring only, so a long
// prompt cannot push the experts that decoding keeps using out of the cache.

int qw_experts_cached(qw_experts *x, int layer, int id) {
    if (x->map) return 1;
    qw_mutex_lock(x->mu);
    const int r = x->where[key_of(x, layer, id)] >= 0;
    qw_mutex_unlock(x->mu);
    return r;
}

int qw_experts_direct(const qw_experts *x) { return x->map == NULL; }

// bypass-ring slots that can take a load now (not pinned, not loading)
int qw_experts_bypass_free(qw_experts *x) {
    if (x->map) return 1 << 20;
    int n = 0;
    qw_mutex_lock(x->mu);
    for (int s = x->n_cached; s < x->n_slots; s++) n += !x->slots[s].pins && x->slots[s].state != S_LOADING;
    qw_mutex_unlock(x->mu);
    return n;
}

void qw_experts_request_bypass(qw_experts *x, int layer, const int *ids, int n) {
    if (x->map) return;
    qw_mutex_lock(x->mu);
    for (int i = 0; i < n; i++) {
        const int key = key_of(x, layer, ids[i]);
        x->count[key] += 1.0f;   // once per batch, however many prompt tokens use it
        int s = x->where[key];
        if (s >= 0) {
            x->st.hits++;
            bump(x, s);
        } else {
            x->st.misses++;
            for (int tries = 0; tries <= TRANSIENT_SLOTS; tries++) {
                s = x->n_cached + x->transient_next;
                x->transient_next = (x->transient_next + 1) % TRANSIENT_SLOTS;
                if (!x->slots[s].pins && x->slots[s].state != S_LOADING) break;
                s = -1;
            }
            if (s < 0) QW_DIE("expert bypass ring full (request at most %d misses at a time)", TRANSIENT_SLOTS);
            slot *sl = &x->slots[s];
            if (sl->key >= 0) x->where[sl->key] = -1;
            sl->key = key; sl->state = S_LOADING; sl->prefetched = 0;
            x->where[key] = s;
            const qw_layer *L = &x->m->layers[layer];
            job *j = &x->jobs[(x->job_head + x->job_count) % MAX_JOBS];
            j->slot = s;
            j->off = L->ex_offset + (int64_t) ids[i] * (int64_t) L->ex_blob;
            j->size = L->ex_blob;
            j->prio = 1;
            x->job_count++;
        }
        x->slots[s].pins++;
    }
    qw_cond_broadcast(x->cv_job);
    qw_mutex_unlock(x->mu);
}

void qw_experts_unpin(qw_experts *x, int layer, int id) {
    if (x->map) return;
    qw_mutex_lock(x->mu);
    const int s = x->where[key_of(x, layer, id)];
    if (s >= 0 && x->slots[s].pins > 0) x->slots[s].pins--;
    qw_mutex_unlock(x->mu);
}

// ---- warm start: the hottest experts of the last run, saved at exit and reloaded at startup

#define HOT_MAGIC 0x31544f48u   // "HOT1"

int qw_experts_save_hot(qw_experts *x, const char *path) {
    if (x->map || !x->n_cached) return 0;
    const int nkeys = x->n_layers * x->n_expert;
    int n = 0;
    int *keys = malloc(sizeof(int) * (size_t) nkeys);
    for (int k = 0; k < nkeys; k++) if (x->count[k] > 0) keys[n++] = k;
    // top n_cached by count (selection by repeated threshold would be faster; this runs once at exit)
    for (int i = 0; i < n && i < x->n_cached; i++) {
        int b = i;
        for (int j = i + 1; j < n; j++) if (x->count[keys[j]] > x->count[keys[b]]) b = j;
        int t = keys[i]; keys[i] = keys[b]; keys[b] = t;
    }
    n = QW_MIN(n, x->n_cached);
    FILE *f = fopen(path, "wb");
    if (!f) { free(keys); return -1; }
    const uint32_t hdr[3] = { HOT_MAGIC, (uint32_t) nkeys, (uint32_t) n };
    fwrite(hdr, sizeof hdr, 1, f);
    for (int i = 0; i < n; i++) { fwrite(&keys[i], 4, 1, f); fwrite(&x->count[keys[i]], 4, 1, f); }
    fclose(f);
    free(keys);
    return n;
}

static int cmp_int(const void *a, const void *b) { return *(const int *) a - *(const int *) b; }

int qw_experts_warm(qw_experts *x, const char *path) {
    if (x->map || !x->n_cached) return 0;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    uint32_t hdr[3];
    const int nkeys = x->n_layers * x->n_expert;
    if (fread(hdr, sizeof hdr, 1, f) != 1 || hdr[0] != HOT_MAGIC || hdr[1] != (uint32_t) nkeys) { fclose(f); return 0; }
    // no more than the cache holds, and leave queue room for real requests
    const int n = (int) QW_MIN(hdr[2], (uint32_t) QW_MIN(x->n_cached, MAX_JOBS - 1024));
    int *keys = malloc(sizeof(int) * (size_t) QW_MAX(n, 1));
    int m = 0;
    qw_mutex_lock(x->mu);
    for (int i = 0; i < n; i++) {
        int k; float cnt;
        if (fread(&k, 4, 1, f) != 1 || fread(&cnt, 4, 1, f) != 1) break;
        if (k < 0 || k >= nkeys) continue;
        (void) cnt;   // saved counts are not restored: see the header
        x->count[k] = 0.0f;
        keys[m++] = k;
    }
    // ascending key = ascending file offset: one sequential sweep through experts.bin
    qsort(keys, (size_t) m, sizeof(int), cmp_int);
    for (int i = 0; i < m; i++) start_load(x, keys[i] / x->n_expert, keys[i] % x->n_expert, -1);
    qw_mutex_unlock(x->mu);
    fclose(f);
    free(keys);
    return m;
}

// the I/O threads update the byte count: read and reset under the lock (mmap mode has neither)
qw_experts_stats qw_experts_get_stats(qw_experts *x) {
    if (!x->mu) return x->st;
    qw_mutex_lock(x->mu);
    const qw_experts_stats st = x->st;
    qw_mutex_unlock(x->mu);
    return st;
}
void qw_experts_reset_stats(qw_experts *x) {
    if (x->mu) qw_mutex_lock(x->mu);
    const int s = x->st.slots;
    memset(&x->st, 0, sizeof x->st);
    x->st.slots = s;
    if (x->mu) qw_mutex_unlock(x->mu);
}
