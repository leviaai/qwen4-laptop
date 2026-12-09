// PLE n-gram rows: hash exactly as llama.cpp does, fetch 72-byte IQ4_NL rows from ngram.bin.
#include "ngram.h"
#include "kernels.h"
#include "platform.h"

#define PAGE 4096

typedef struct { uint64_t page; int32_t prev, next; } lru_node;

struct qw_ngram {
    const qw_model *m;
    qw_ngram_params p;
    int type, dim, row_size, rows_per_page;
    uint64_t rows;
    // mmap mode
    const uint8_t *map;
    size_t map_size;
    // direct mode: LRU page cache, open addressing hash page -> slot
    qw_file *f;
    uint8_t *pages;
    lru_node *nodes;
    int n_pages, head, tail, used;
    int32_t *table;
    int table_mask;
    uint8_t *io_buf;
    qw_ngram_stats st;
};

void qw_ngram_hash(const qw_hparams *hp, int32_t tok, const int32_t *prev, uint32_t *rows) {
    // ctx[0] = the token; walking back, a missing token or PLE-EOS cuts the window, and the
    // cut position and everything older read as PLE-EOS. The token's own EOS does not cut.
    int64_t ctx[4];
    ctx[0] = tok;
    int cut = 0;
    for (int s = 1; s < hp->ple_ngram; s++) {
        const int32_t t = cut ? -1 : prev[s - 1];
        cut = cut || t < 0 || t == hp->ple_eos;
        ctx[s] = cut ? hp->ple_eos : t;
    }
    for (int n = 2; n <= hp->ple_ngram; n++) {
        uint64_t mixed = (uint64_t) ctx[0] * hp->ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t) ctx[j] * hp->ple_mult[j];
        const int base = (n - 2) * hp->ple_heads_per_ngram;
        for (int g = 0; g < hp->ple_heads_per_ngram; g++) {
            const int h = base + g;
            rows[h] = (uint32_t) (mixed % hp->ple_vocab[h] + hp->ple_offset[h]);
        }
    }
}

qw_ngram *qw_ngram_open(qw_model *m, qw_ngram_params p) {
    qw_ngram *g = calloc(1, sizeof *g);
    g->m = m;
    g->p = p;
    const json *ng = json_get(m->manifest, "ngram");
    g->type = qw_type_from_name(json_str(json_get(ng, "type"), ""));
    g->dim = (int) json_int(json_get(ng, "dim"), 0);
    g->rows = (uint64_t) json_int(json_get(ng, "rows"), 0);
    g->row_size = (int) json_int(json_get(ng, "row_size"), 0);
    g->rows_per_page = (int) json_int(json_get(ng, "rows_per_page"), 0);
    if (g->type < 0 || g->dim != m->hp.ple_dim || (size_t) g->row_size != qw_row_bytes(g->type, g->dim) || g->rows_per_page < 1)
        QW_DIE("manifest n-gram layout is invalid");
    char path[1200];
    snprintf(path, sizeof path, "%s/%s", m->dir, json_str(json_get(ng, "file"), "ngram.bin"));
    if (!p.direct) {
        g->map = qw_mmap(path, &g->map_size);
        if (!g->map) QW_DIE("cannot map %s", path);
        return g;
    }
    g->f = qw_file_open(path, 1);
    if (!g->f) QW_DIE("cannot open %s", path);
    g->n_pages = (int) QW_MAX(64, p.cache_bytes / PAGE);
    g->pages = qw_alloc((size_t) g->n_pages * PAGE);
    g->nodes = qw_alloc((size_t) g->n_pages * sizeof(lru_node));
    int tsize = 1;
    while (tsize < g->n_pages * 2) tsize <<= 1;
    g->table = qw_alloc((size_t) tsize * sizeof(int32_t));
    for (int i = 0; i < tsize; i++) g->table[i] = -1;
    g->table_mask = tsize - 1;
    g->head = g->tail = -1;
    g->io_buf = qw_alloc(PAGE);
    g->st.pages = g->n_pages;
    return g;
}

void qw_ngram_close(qw_ngram *g) {
    if (!g) return;
    if (g->map) qw_munmap(g->map, g->map_size);
    if (g->f) qw_file_close(g->f);
    qw_free(g->pages); qw_free(g->nodes); qw_free(g->table); qw_free(g->io_buf);
    free(g);
}

static inline uint32_t hash_page(uint64_t p) { p *= 0x9E3779B97F4A7C15ull; return (uint32_t) (p >> 32); }

static int table_find(qw_ngram *g, uint64_t page) {
    for (uint32_t i = hash_page(page) & (uint32_t) g->table_mask;; i = (i + 1) & (uint32_t) g->table_mask) {
        int s = g->table[i];
        if (s < 0) return -1;
        if (g->nodes[s].page == page) return s;
    }
}

static void table_remove(qw_ngram *g, uint64_t page) {
    uint32_t i = hash_page(page) & (uint32_t) g->table_mask;
    while (g->table[i] >= 0 && g->nodes[g->table[i]].page != page) i = (i + 1) & (uint32_t) g->table_mask;
    if (g->table[i] < 0) return;
    g->table[i] = -1;
    // re-insert the rest of the cluster (linear probing deletion)
    for (uint32_t j = (i + 1) & (uint32_t) g->table_mask; g->table[j] >= 0; j = (j + 1) & (uint32_t) g->table_mask) {
        int s = g->table[j];
        g->table[j] = -1;
        uint32_t k = hash_page(g->nodes[s].page) & (uint32_t) g->table_mask;
        while (g->table[k] >= 0) k = (k + 1) & (uint32_t) g->table_mask;
        g->table[k] = s;
    }
}

static void table_insert(qw_ngram *g, uint64_t page, int s) {
    uint32_t k = hash_page(page) & (uint32_t) g->table_mask;
    while (g->table[k] >= 0) k = (k + 1) & (uint32_t) g->table_mask;
    g->table[k] = s;
}

static void lru_unlink(qw_ngram *g, int s) {
    lru_node *n = &g->nodes[s];
    if (n->prev >= 0) g->nodes[n->prev].next = n->next; else g->head = n->next;
    if (n->next >= 0) g->nodes[n->next].prev = n->prev; else g->tail = n->prev;
}

static void lru_push_front(qw_ngram *g, int s) {
    lru_node *n = &g->nodes[s];
    n->prev = -1; n->next = g->head;
    if (g->head >= 0) g->nodes[g->head].prev = s;
    g->head = s;
    if (g->tail < 0) g->tail = s;
}

static const uint8_t *page_get(qw_ngram *g, uint64_t page) {
    int s = table_find(g, page);
    if (s >= 0) {
        g->st.hits++;
        lru_unlink(g, s);
        lru_push_front(g, s);
        return g->pages + (size_t) s * PAGE;
    }
    g->st.misses++;
    if (g->used < g->n_pages) s = g->used++;
    else {
        s = g->tail;
        lru_unlink(g, s);
        table_remove(g, g->nodes[s].page);
    }
    if (qw_file_read(g->f, g->pages + (size_t) s * PAGE, PAGE, (int64_t) page * PAGE)) QW_DIE("n-gram read failed at page %llu", (unsigned long long) page);
    g->nodes[s].page = page;
    table_insert(g, page, s);
    lru_push_front(g, s);
    return g->pages + (size_t) s * PAGE;
}

void qw_ngram_fetch(qw_ngram *g, const uint32_t *rows, int n, float *out) {
    double t0 = qw_time();
    for (int i = 0; i < n; i++) {
        if (rows[i] >= g->rows) QW_DIE("n-gram row %u out of range", rows[i]);
        const uint64_t page = rows[i] / (uint64_t) g->rows_per_page;
        const size_t in_page = (size_t) (rows[i] % (uint64_t) g->rows_per_page) * (size_t) g->row_size;
        const uint8_t *src = g->map ? g->map + page * PAGE + in_page : page_get(g, page) + in_page;
        qw_dequant_row(g->type, src, out + (size_t) i * g->dim, g->dim);
    }
    g->st.lookups += (uint64_t) n;
    g->st.time_s += qw_time() - t0;
}

qw_ngram_stats qw_ngram_get_stats(qw_ngram *g) { return g->st; }
