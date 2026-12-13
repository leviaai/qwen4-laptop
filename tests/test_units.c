// Unit tests that need no model: sampler, chat template, JSON parser (with fuzzing), expert cache,
// n-gram row cache, Ctrl-C and line input. Run by `make test`; `make asan` and `make tsan` run them
// again under AddressSanitizer + UBSan and ThreadSanitizer.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif
#include "../src/common.h"
#include "../src/decode.h"
#include "../src/experts.h"
#include "../src/json.h"
#include "../src/kernels.h"
#include "../src/model.h"
#include "../src/ngram.h"
#include "../src/platform.h"
#include "../src/sampler.h"
#include "../src/tokenizer.h"
#include "../src/cpu.h"
#include "../src/tuner.h"

static int failures = 0, section_start = 0;   // OK(): no failures since the section began
#define OK() (failures == section_start ? "ok" : "FAILED (see above)")
#define CHECK(c, ...) do { if (!(c)) { failures++; printf("    FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t) (rng >> 16); }

static char tmpdir[256];

static double cpu_seconds(void) { return qw_cpu_seconds(); }

// ---------------------------------------------------------------- sampler

// The sampler as it was before the heap top-k (selection sort), as the reference: on logits without
// ties the new one must pick exactly the same tokens from the same random stream.
static uint64_t ref_rng;
static double ref_rnd01(void) {
    ref_rng ^= ref_rng << 13; ref_rng ^= ref_rng >> 7; ref_rng ^= ref_rng << 17;
    return (double) (ref_rng >> 11) * (1.0 / 9007199254740992.0);
}

static int32_t ref_sample(const qw_sampler_params *p, const float *logits, int n, int32_t *idx, float *prob) {
    if (p->temperature <= 0.0f) return qw_argmax(logits, n);
    int k = p->top_k > 0 ? p->top_k : 1000;
    if (k > n) k = n;
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < k && i < n; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++) if (logits[idx[j]] > logits[idx[best]]) best = j;
        int32_t t = idx[i]; idx[i] = idx[best]; idx[best] = t;
    }
    const float mx = logits[idx[0]];
    double sum = 0;
    for (int i = 0; i < k; i++) { prob[i] = expf((logits[idx[i]] - mx) / p->temperature); sum += prob[i]; }
    for (int i = 0; i < k; i++) prob[i] = (float) (prob[i] / sum);
    if (p->min_p > 0) {
        const float floor = prob[0] * p->min_p;
        int keep = 1;
        while (keep < k && prob[keep] >= floor) keep++;
        k = keep;
    }
    if (p->top_p > 0 && p->top_p < 1.0f) {
        double c = 0;
        int keep = 0;
        while (keep < k) { c += prob[keep++]; if (c >= p->top_p) break; }
        k = keep;
    }
    double tot = 0;
    for (int i = 0; i < k; i++) tot += prob[i];
    double r = ref_rnd01() * tot;
    for (int i = 0; i < k; i++) { r -= prob[i]; if (r <= 0) return idx[i]; }
    return idx[k - 1];
}

// distinct logits (a shuffled ramp in steps of 1/64, exact in float), so there are no ties
static void random_logits(float *v, int n) {
    for (int i = 0; i < n; i++) v[i] = (float) i / 64.0f - 20.0f;
    for (int i = n - 1; i > 0; i--) { int j = (int) (rnd() % (uint32_t) (i + 1)); float t = v[i]; v[i] = v[j]; v[j] = t; }
}

static void test_sampler(void) {
    printf("sampler\n");
    section_start = failures;
    const int n = 4096;
    float *l = malloc(sizeof(float) * n), *l2 = malloc(sizeof(float) * n), *prob = malloc(sizeof(float) * n);
    int32_t *idx = malloc(sizeof(int32_t) * n);
    const struct { int top_k; float temp, top_p, min_p; int reps; } cfg[] = {
        { 20, 0.7f, 0.8f, 0.0f, 200 },  // the defaults
        { 1, 0.7f, 1.0f, 0.0f, 50 },
        { 5, 1.5f, 1.0f, 0.0f, 100 },
        { 0, 1.0f, 0.95f, 0.0f, 20 },   // --top-k 0: the 1000 best
        { 50, 2.0f, 1.0f, 0.05f, 100 },
        { 4096, 30.0f, 1.0f, 0.0f, 5 }, // k = the whole vocabulary
        { 20, 0.0f, 1.0f, 0.0f, 50 },   // greedy
    };
    int bad = 0, total = 0;
    for (size_t c = 0; c < sizeof cfg / sizeof cfg[0]; c++) {
        qw_sampler_params p = { 0 };
        p.temperature = cfg[c].temp; p.top_k = cfg[c].top_k; p.top_p = cfg[c].top_p; p.min_p = cfg[c].min_p;
        p.repeat_penalty = 1.0f; p.seed = 12345 + c;
        qw_sampler *s = qw_sampler_new(p, n);
        ref_rng = p.seed;
        for (int r = 0; r < cfg[c].reps; r++) {
            random_logits(l, n);
            memcpy(l2, l, sizeof(float) * n);
            const int32_t a = qw_sampler_sample(s, l), b = ref_sample(&p, l2, n, idx, prob);
            bad += a != b;
            total++;
        }
        qw_sampler_free(s);
    }
    CHECK(!bad, "%d of %d sampled tokens differ from the selection-sort sampler", bad, total);
    printf("  same tokens as the old sampler on %d draws over 7 settings: %s\n", total, bad ? "NO" : "ok");

    // ties: 9 tokens share the top logit; with top_k 4 the candidates are the 4 lowest ids among them
    for (int i = 0; i < n; i++) l[i] = -5.0f;
    const int tied[9] = { 4000, 17, 2500, 3, 999, 64, 1234, 8, 77 };
    for (int i = 0; i < 9; i++) l[tied[i]] = 3.0f;
    qw_sampler_params p = { 0 };
    p.temperature = 1.0f; p.top_k = 4; p.top_p = 1.0f; p.repeat_penalty = 1.0f; p.seed = 7;
    qw_sampler *s = qw_sampler_new(p, n);
    int seen[4] = { 0 }, other = 0;
    const int want[4] = { 3, 8, 17, 64 };
    for (int r = 0; r < 400; r++) {
        memcpy(l2, l, sizeof(float) * n);
        const int32_t t = qw_sampler_sample(s, l2);
        int hit = 0;
        for (int k = 0; k < 4; k++) if (t == want[k]) { seen[k]++; hit = 1; }
        other += !hit;
    }
    qw_sampler_free(s);
    CHECK(!other && seen[0] && seen[1] && seen[2] && seen[3], "tied logits: candidates are not the lowest ids (other %d)", other);
    printf("  tied logits resolved by lowest token id: %s\n", other ? "NO" : "ok");

    // speed at the real vocabulary size (information only: timings vary by machine)
    const int nv = 248320;
    float *big = malloc(sizeof(float) * nv), *big2 = malloc(sizeof(float) * nv), *bprob = malloc(sizeof(float) * nv);
    int32_t *bidx = malloc(sizeof(int32_t) * nv);
    random_logits(big, nv);
    for (int c = 0; c < 2; c++) {
        qw_sampler_params q = { 0 };
        q.temperature = 0.7f; q.top_k = c ? 0 : 20; q.top_p = 0.8f; q.repeat_penalty = 1.0f;
        qw_sampler *sv = qw_sampler_new(q, nv);
        const int reps = c ? 3 : 20;
        double t0 = qw_time();
        for (int r = 0; r < reps; r++) { memcpy(big2, big, sizeof(float) * nv); qw_sampler_sample(sv, big2); }
        const double t_new = (qw_time() - t0) / reps;
        const int ref_reps = c ? 1 : 5;
        t0 = qw_time();
        for (int r = 0; r < ref_reps; r++) ref_sample(&q, big, nv, bidx, bprob);
        const double t_old = (qw_time() - t0) / ref_reps;
        printf("  vocabulary %d, --top-k %-4d: %.2f ms per token (selection sort: %.1f ms)\n", nv, q.top_k, 1e3 * t_new, 1e3 * t_old);
        qw_sampler_free(sv);
    }
    free(big); free(big2); free(bprob); free(bidx);
    free(l); free(l2); free(prob); free(idx);
}

// ---------------------------------------------------------------- chat template

static void test_chat_format(void) {
    printf("chat template\n");
    section_start = failures;
    const char *roles[1] = { "user" }, *msgs[1] = { "Hello there" };
    char buf[1024];
    const int len = qw_chat_format("Be brief.", roles, msgs, 1, "off", buf, sizeof buf);
    CHECK(len > 0 && (size_t) len == strlen(buf), "length %d vs strlen %zu", len, strlen(buf));
    CHECK(strstr(buf, "<|im_start|>system\nBe brief.<|im_end|>") != NULL, "system turn missing: %s", buf);
    CHECK(len >= 15 && !strcmp(buf + len - 15, "<think></think>"), "effort off must end with an empty think block");
    // exact fit, one byte short, no room at all
    char *exact = malloc((size_t) len + 1);
    CHECK(qw_chat_format("Be brief.", roles, msgs, 1, "off", exact, (size_t) len + 1) == len && !strcmp(exact, buf), "exact fit failed");
    memset(exact, 'X', (size_t) len + 1);
    CHECK(qw_chat_format("Be brief.", roles, msgs, 1, "off", exact, (size_t) len) == -1, "too small must return -1");
    CHECK(exact[0] == 0, "too small must leave an empty string, got '%.10s'", exact);
    char canary = 'Z';
    CHECK(qw_chat_format(NULL, roles, msgs, 1, "high", &canary, 0) == -1 && canary == 'Z', "buflen 0 must not write");
    free(exact);
    printf("  formats, fits exactly, fails cleanly when too small: %s\n", OK());
}

// ---------------------------------------------------------------- JSON

static const char *sample_json =
    "{\"format_version\": 1, \"model\": \"Qwen4 \\u00e9 \\ud83d\\ude00\", \"hparams\": {\"block_count\": 40,"
    " \"mult\": [11400714819323198485, 2654435761], \"eps\": 1e-06, \"neg\": -42, \"ok\": true, \"none\": null},"
    " \"tensors\": [{\"name\": \"a\", \"shape\": [2048, 4], \"offset\": 123456789012}, {\"name\": \"b\\n\\\"q\\\"\"}]}";

static void test_json(void) {
    printf("json\n");
    section_start = failures;
    char err[128];
    json *j = json_parse(sample_json, err, sizeof err);
    CHECK(j != NULL, "sample did not parse: %s", err);
    if (j) {
        const json *hp = json_get(j, "hparams");
        CHECK(json_int(json_get(hp, "block_count"), 0) == 40, "block_count");
        CHECK((uint64_t) json_int(json_at(json_get(hp, "mult"), 0), 0) == 11400714819323198485ull, "64-bit integer not exact");
        CHECK(json_int(json_get(hp, "neg"), 0) == -42, "negative integer");
        CHECK(fabs(json_num(json_get(hp, "eps"), 0) - 1e-6) < 1e-12, "float");
        CHECK(json_int(json_get(hp, "ok"), 0) == 1 && json_get(hp, "none")->kind == JSON_NULL, "bool/null");
        CHECK(!strcmp(json_str(json_get(j, "model"), ""), "Qwen4 \xc3\xa9 \xf0\x9f\x98\x80"), "\\u escapes and surrogate pair");
        const json *t = json_get(j, "tensors");
        CHECK(json_len(t) == 2 && json_int(json_get(json_at(t, 0), "offset"), 0) == 123456789012ll, "array / big offset");
        CHECK(!strcmp(json_str(json_get(json_at(t, 1), "name"), ""), "b\n\"q\""), "string escapes");
        json_free(j);
    }
    // malformed input: rejected without reading past the end (ASan checks this in make asan)
    const char *bad[] = { "\"abc\\", "\"\\u12\"", "\"\\u12", "\"\\ud83d\\u12\"", "[1, 2", "{\"a\" 1}", "{\"a\": }", "\"open", "", "[", "{", "-" , "tru" };
    int rejected = 0;
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        json *b = json_parse(bad[i], err, sizeof err);
        // a lone "-" parses as the number 0 (strtod reads nothing): accepted, but never out of bounds
        if (!b) rejected++;
        json_free(b);
    }
    CHECK(rejected >= (int) (sizeof bad / sizeof bad[0]) - 1, "malformed inputs accepted: %d of %zu rejected", rejected, sizeof bad / sizeof bad[0]);
    // nesting: 64 levels parse, 65 are refused
    char deep[300];
    for (int d = 64; d <= 65; d++) {
        int k = 0;
        for (int i = 0; i < d; i++) deep[k++] = '[';
        for (int i = 0; i < d; i++) deep[k++] = ']';
        deep[k] = 0;
        json *b = json_parse(deep, err, sizeof err);
        CHECK((b != NULL) == (d == 64), "nesting %d: %s", d, b ? "accepted" : err);
        json_free(b);
    }
    char *huge = malloc(200001);
    memset(huge, '[', 200000); huge[200000] = 0;
    json_free(json_parse(huge, err, sizeof err));   // must not exhaust the stack
    free(huge);

    // fuzz: mutate the sample many times; any out-of-bounds read or leak of control shows under ASan
    const size_t len = strlen(sample_json);
    char *m = malloc(len + 1);
    const char pool[] = "{}[]\":,\\u0123456789abcdefABCDEF-+.eEtrnfl \t\n\x01\xff";
    int parsed = 0;
    for (int it = 0; it < 20000; it++) {
        memcpy(m, sample_json, len + 1);
        size_t ml = len;
        const int edits = 1 + (int) (rnd() % 4);
        for (int e = 0; e < edits && ml; e++) {
            const size_t at = rnd() % ml;
            switch (rnd() % 3) {
                case 0: m[at] = pool[rnd() % (sizeof pool - 1)]; break;           // replace
                case 1: memmove(m + at, m + at + 1, ml - at); ml--; break;        // delete
                case 2: m[at] = 0; ml = at; break;                                // truncate
            }
        }
        json *f = json_parse(m, err, sizeof err);
        parsed += f != NULL;
        json_free(f);
    }
    free(m);
    printf("  sample, escapes, 64-bit integers, malformed input, nesting limit, 20000 fuzzed inputs (%d parsed): %s\n",
           parsed, OK());
}

// ---------------------------------------------------------------- expert cache (direct mode, fake model)

#define XL 2        // layers
#define XE 32       // experts per layer
#define XBLOB 8192  // blob bytes (4 KB multiple, as repack.py pads them)

static qw_model xm;

static uint8_t blob_byte(int key, int i) { return (uint8_t) (key * 31 + i * 7 + (i >> 9)); }

static void make_expert_model(void) {
    memset(&xm, 0, sizeof xm);
    snprintf(xm.dir, sizeof xm.dir, "%s", tmpdir);
    xm.hp.n_layer = xm.hp.n_layer_all = XL;
    xm.hp.n_expert = XE;
    for (int il = 0; il < XL; il++) { xm.layers[il].ex_blob = XBLOB; xm.layers[il].ex_offset = (int64_t) il * XE * XBLOB; }
    char path[512];
    snprintf(path, sizeof path, "%s/experts.bin", tmpdir);
    FILE *f = fopen(path, "wb");
    uint8_t *b = malloc(XBLOB);
    for (int key = 0; key < XL * XE; key++) {
        for (int i = 0; i < XBLOB; i++) b[i] = blob_byte(key, i);
        fwrite(b, 1, XBLOB, f);
    }
    free(b);
    fclose(f);
}

static int blob_ok(const uint8_t *p, int layer, int id) {
    const int key = layer * XE + id;
    for (int i = 0; i < XBLOB; i += 61) if (p[i] != blob_byte(key, i)) return 0;
    return p[XBLOB - 1] == blob_byte(key, XBLOB - 1);
}

static qw_experts *open_experts(int n_cached, double io_limit) {
    qw_experts_params p = { 1, (size_t) n_cached * XBLOB, 2, 1, io_limit };
    return qw_experts_open(&xm, p);
}

// reads the stats in a loop while the I/O threads load blobs (TSan: the byte count races without the lock)
static qw_experts *stats_x;
static _Atomic int stats_stop;
static void stats_reader(void *arg) {
    (void) arg;
    uint64_t sink = 0;
    while (!stats_stop) sink += qw_experts_get_stats(stats_x).bytes_read;
    (void) sink;
}

// opening and closing a cache gives back everything it took (budget accounting), and reading the stats
// from another thread while experts load is safe
static void test_experts_lifetime(void) {
    printf("expert cache lifetime\n");
    section_start = failures;
    make_expert_model();
    const size_t a0 = qw_allocated_bytes();
    qw_experts *x = open_experts(8, 0);
    CHECK(qw_allocated_bytes() > a0, "the cache counts its slot memory");
    stats_x = x;
    stats_stop = 0;
    qw_thread *rd = qw_thread_start(stats_reader, NULL);
    for (int it = 0; it < 40; it++) {
        int ids[4];
        for (int i = 0; i < 4; i++) ids[i] = (it * 4 + i) % XE;
        const int l = it % XL;
        qw_experts_request(x, l, ids, 4);
        for (int i = 0; i < 4; i++) CHECK(blob_ok(qw_experts_get(x, l, ids[i]), l, ids[i]), "blob content");
        qw_experts_release(x, l);
        if (it % 10 == 9) qw_experts_reset_stats(x);
    }
    stats_stop = 1;
    qw_thread_join(rd);
    qw_experts_close(x);
    CHECK(qw_allocated_bytes() == a0, "after close %zu bytes still counted (want %zu)", qw_allocated_bytes(), a0);
    printf("  close gives back all memory, stats readable during loads: %s\n", OK());
}

static void test_experts(void) {
    printf("expert cache\n");
    section_start = failures;
    make_expert_model();
    CHECK(qw_experts_ring_bytes(&xm) == 48u * XBLOB, "ring bytes %zu", qw_experts_ring_bytes(&xm));

    qw_experts *x = open_experts(8, 0);
    // repeats inside one request (an MTP verify) count once: 3 distinct misses, no hits
    const int ids1[6] = { 5, 6, 5, 7, 6, 5 };
    qw_experts_reset_stats(x);
    qw_experts_request(x, 1, ids1, 6);
    for (int i = 0; i < 6; i++) CHECK(blob_ok(qw_experts_get(x, 1, ids1[i]), 1, ids1[i]), "blob 1/%d content", ids1[i]);
    qw_experts_release(x, 1);
    qw_experts_stats st = qw_experts_get_stats(x);
    CHECK(st.misses == 3 && st.hits == 0, "repeats: misses %llu hits %llu (want 3, 0)", (unsigned long long) st.misses, (unsigned long long) st.hits);
    const int ids2[3] = { 5, 5, 8 };
    qw_experts_reset_stats(x);
    qw_experts_request(x, 1, ids2, 3);
    for (int i = 0; i < 3; i++) CHECK(blob_ok(qw_experts_get(x, 1, ids2[i]), 1, ids2[i]), "blob content");
    qw_experts_release(x, 1);
    st = qw_experts_get_stats(x);
    CHECK(st.hits == 1 && st.misses == 1, "second request: hits %llu misses %llu (want 1, 1)", (unsigned long long) st.hits, (unsigned long long) st.misses);

    // random workload, two layers in flight like the forward pass (request A, request B, use A, use
    // B, release both), with prefetches: every blob read while pinned must be intact, and hits +
    // misses must equal the distinct experts asked for
    uint64_t distinct = 0;
    qw_experts_reset_stats(x);
    for (int it = 0; it < 3000; it++) {
        int ids[2][12], n[2];
        for (int l = 0; l < 2; l++) {
            n[l] = 1 + (int) (rnd() % 12);
            for (int i = 0; i < n[l]; i++) {
                // skewed: low ids are hot
                const uint32_t r = rnd() % 100;
                ids[l][i] = r < 60 ? (int) (r % 6) : (int) (rnd() % XE);
            }
            for (int i = 0; i < n[l]; i++) {
                int rep = 0;
                for (int j = 0; j < i; j++) rep |= ids[l][j] == ids[l][i];
                distinct += !rep;
            }
            qw_experts_request(x, l, ids[l], n[l]);
        }
        if (it % 7 == 0) { const int pf[3] = { (int) (rnd() % XE), (int) (rnd() % XE), (int) (rnd() % XE) }; qw_experts_prefetch(x, 0, pf, 3); }
        for (int l = 0; l < 2; l++)
            for (int i = 0; i < n[l]; i++) {
                const uint8_t *p = rnd() % 2 ? qw_experts_get(x, l, ids[l][i]) : NULL;
                if (!p) while (!(p = qw_experts_try(x, l, ids[l][i]))) {}
                if (!blob_ok(p, l, ids[l][i])) { CHECK(0, "blob %d/%d corrupted while pinned (iteration %d)", l, ids[l][i], it); it = 1 << 30; break; }
            }
        qw_experts_release(x, 0);
        qw_experts_release(x, 1);
    }
    st = qw_experts_get_stats(x);
    CHECK(st.hits + st.misses == distinct, "hits+misses %llu, distinct requested %llu", (unsigned long long) (st.hits + st.misses), (unsigned long long) distinct);
    printf("  3000 random two-layer rounds: hit rate %.1f%% with 8 slots, data intact: %s\n",
           100.0 * st.hits / QW_MAX(1, st.hits + st.misses), OK());

    // bypass ring (prefill streaming): misses load into the ring, never into the cache
    CHECK(qw_experts_bypass_free(x) == 48, "bypass ring free %d (want 48)", qw_experts_bypass_free(x));
    const int bp[3] = { 20, 21, 22 };
    qw_experts_request_bypass(x, 1, bp, 3);
    for (int i = 0; i < 3; i++) CHECK(blob_ok(qw_experts_get(x, 1, bp[i]), 1, bp[i]), "bypass blob content");
    CHECK(qw_experts_bypass_free(x) <= 45, "pinned bypass slots must not count as free");
    for (int i = 0; i < 3; i++) qw_experts_unpin(x, 1, bp[i]);
    CHECK(qw_experts_bypass_free(x) == 48, "bypass ring after unpin: %d free", qw_experts_bypass_free(x));

    // warm start: save the hot set, reload it in a new cache, and the same experts are hits at once
    char hot[512];
    snprintf(hot, sizeof hot, "%s/hot.bin", tmpdir);
    const int saved = qw_experts_save_hot(x, hot);
    CHECK(saved == 8, "saved %d experts (want 8 = the cache size)", saved);
    qw_experts_close(x);
    qw_experts *y = open_experts(8, 0);
    const int warmed = qw_experts_warm(y, hot);
    CHECK(warmed == saved, "warmed %d of %d", warmed, saved);
    int warm_ids[XL][XE], nw[XL] = { 0 };
    for (int l = 0; l < XL; l++) for (int i = 0; i < XE; i++) if (qw_experts_cached(y, l, i)) warm_ids[l][nw[l]++] = i;
    CHECK(nw[0] + nw[1] == saved, "cached after warm-up: %d", nw[0] + nw[1]);
    qw_experts_reset_stats(y);
    for (int l = 0; l < XL; l++) {
        qw_experts_request(y, l, warm_ids[l], nw[l]);
        for (int i = 0; i < nw[l]; i++) CHECK(blob_ok(qw_experts_get(y, l, warm_ids[l][i]), l, warm_ids[l][i]), "warm blob content");
        qw_experts_release(y, l);
    }
    st = qw_experts_get_stats(y);
    CHECK(st.misses == 0 && (int) st.hits == saved, "after warm start: hits %llu misses %llu", (unsigned long long) st.hits, (unsigned long long) st.misses);
    qw_experts_close(y);
    // a warm start must not pin the last run's experts: experts the new run uses once each replace
    // all the warmed ones that it does not use (the saved counts are high; the new ones are used once)
    qw_experts *xw = open_experts(8, 0);
    CHECK(qw_experts_warm(xw, hot) == saved, "second warm start");
    for (int l = 0; l < XL; l++) for (int i = 0; i < XE; i++)   // let the warm loads finish (try() counts nothing)
        if (qw_experts_cached(xw, l, i)) while (!qw_experts_try(xw, l, i)) {}
    int fresh[8], nf = 0;
    for (int i = 0; i < XE && nf < 8; i++) if (!qw_experts_cached(xw, 0, i)) fresh[nf++] = i;
    CHECK(nf == 8, "8 uncached experts on layer 0 (found %d)", nf);
    for (int i = 0; i < nf; i++) {
        qw_experts_request(xw, 0, &fresh[i], 1);
        CHECK(blob_ok(qw_experts_get(xw, 0, fresh[i]), 0, fresh[i]), "fresh blob content");
        qw_experts_release(xw, 0);
    }
    int kept = 0;
    for (int i = 0; i < nf; i++) kept += qw_experts_cached(xw, 0, fresh[i]);
    CHECK(kept == nf, "after a warm start, %d of %d newly used experts stayed cached", kept, nf);
    qw_experts_close(xw);
    printf("  bypass ring, warm-start save and reload (warmed experts do not crowd out new ones): %s\n", OK());

    // --io-limit sleeps: 12 blobs at 24 blobs/s take ~0.5 s of wall time and almost no CPU time
    qw_experts *z = open_experts(16, 24.0 * XBLOB);
    int ids[12];
    for (int i = 0; i < 12; i++) ids[i] = i;
    const double w0 = qw_time(), c0 = cpu_seconds();
    qw_experts_request(z, 0, ids, 12);
    for (int i = 0; i < 12; i++) CHECK(blob_ok(qw_experts_get(z, 0, i), 0, i), "throttled blob content");
    qw_experts_release(z, 0);
    const double wall = qw_time() - w0, cpu = cpu_seconds() - c0;
    CHECK(wall > 0.4, "throttle too fast: %.3f s for 12 blobs at 24/s", wall);
    CHECK(cpu < 0.25 * wall, "throttle burns CPU: %.3f s CPU over %.3f s wall", cpu, wall);
    printf("  --io-limit: %.2f s wall, %.3f s CPU (sleeps, does not spin)\n", wall, cpu);
    qw_experts_close(z);

    // layers with different blob sizes: slots per size class, the same number per layer. 4 slots per
    // layer of 8 KB + 12 KB fit where slots of the largest size held only 6
    const size_t sz[XL] = { XBLOB, XBLOB + 4096 };
    xm.layers[0].ex_blob = sz[0]; xm.layers[0].ex_offset = 0;
    xm.layers[1].ex_blob = sz[1]; xm.layers[1].ex_offset = (int64_t) XE * (int64_t) sz[0];
    char path[512];
    snprintf(path, sizeof path, "%s/experts.bin", tmpdir);
    FILE *f = fopen(path, "wb");
    uint8_t *buf = malloc(sz[1]);
    for (int l = 0; l < XL; l++)
        for (int e = 0; e < XE; e++) {
            for (size_t i = 0; i < sz[l]; i++) buf[i] = blob_byte(l * XE + e, (int) i);
            fwrite(buf, 1, sz[l], f);
        }
    fclose(f);
    qw_experts_params mp = { 1, 4 * (sz[0] + sz[1]), 2, 1, 0 };
    qw_experts *w = qw_experts_open(&xm, mp);
    CHECK(qw_experts_get_stats(w).slots == 8, "mixed sizes: %d slots (want 8)", qw_experts_get_stats(w).slots);
    for (int it = 0; it < 500; it++) {
        const int l = (int) (rnd() % XL), n = 1 + (int) (rnd() % 4);
        int ids4[4];
        for (int i = 0; i < n; i++) ids4[i] = (int) (rnd() % XE);
        qw_experts_request(w, l, ids4, n);
        for (int i = 0; i < n; i++) {
            const uint8_t *q = qw_experts_get(w, l, ids4[i]);
            int good = 1;
            for (size_t k = 0; k < sz[l]; k += 97) good &= q[k] == blob_byte(l * XE + ids4[i], (int) k);
            good &= q[sz[l] - 1] == blob_byte(l * XE + ids4[i], (int) sz[l] - 1);
            if (!good) { CHECK(0, "mixed sizes: blob %d/%d corrupted (iteration %d)", l, ids4[i], it); it = 1 << 30; break; }
        }
        qw_experts_release(w, l);
    }
    qw_experts_close(w);
    free(buf);
    printf("  slots per blob size (8 KB + 12 KB layers: 8 slots, not 6), data intact: %s\n", OK());
}

// ---------------------------------------------------------------- n-gram row cache (direct mode)

#define NG_DIM 8
#define NG_ROWS 5000

static void test_ngram(void) {
    printf("n-gram row cache\n");
    section_start = failures;
    char path[512], manifest[256];
    snprintf(path, sizeof path, "%s/ngram.bin", tmpdir);
    // F32 rows of 8 floats (32 bytes): 128 rows per 4 KB page, row r holds r*8 + j
    FILE *f = fopen(path, "wb");
    for (int r = 0; r < NG_ROWS; r++) for (int j = 0; j < NG_DIM; j++) { float v = (float) (r * NG_DIM + j); fwrite(&v, 4, 1, f); }
    const int pad = (int) ((4096 - (NG_ROWS * 32) % 4096) % 4096);
    for (int i = 0; i < pad; i++) fputc(0, f);
    fclose(f);
    snprintf(manifest, sizeof manifest,
             "{\"ngram\": {\"file\": \"ngram.bin\", \"type\": \"F32\", \"dim\": %d, \"rows\": %d, \"row_size\": 32, \"rows_per_page\": 128}}",
             NG_DIM, NG_ROWS);
    qw_model m;
    memset(&m, 0, sizeof m);
    snprintf(m.dir, sizeof m.dir, "%s", tmpdir);
    m.manifest = json_parse(manifest, NULL, 0);
    m.hp.ple_dim = NG_DIM;
    m.hp.ple_heads = 16;
    qw_ngram_params np = { 1, 0 };   // the smallest cache: 1024 rows
    qw_ngram *g = qw_ngram_open(&m, np);
    CHECK(qw_ngram_get_stats(g).pages == 1024, "cache rows %d", qw_ngram_get_stats(g).pages);

    // one row at a time against a reference LRU of 1024 rows: the same hits, and the right values.
    // Rows come from 3000, skewed, so the cache keeps evicting (hash-table deletes and re-inserts).
    static int64_t last_use[NG_ROWS];
    static uint8_t in_cache[NG_ROWS];
    int ref_used = 0, ref_hits = 0, wrong = 0;
    float out[16 * NG_DIM];
    for (int it = 0; it < 20000; it++) {
        const uint32_t r = rnd() % 100 < 70 ? rnd() % 800 : rnd() % 3000;
        qw_ngram_fetch(g, &r, 1, out);
        for (int j = 0; j < NG_DIM; j++) wrong += out[j] != (float) (r * NG_DIM + j);
        if (in_cache[r]) ref_hits++;
        else {
            if (ref_used == 1024) {
                int victim = -1;
                for (int k = 0; k < NG_ROWS; k++) if (in_cache[k] && (victim < 0 || last_use[k] < last_use[victim])) victim = k;
                in_cache[victim] = 0;
            } else ref_used++;
            in_cache[r] = 1;
        }
        last_use[r] = it;
    }
    qw_ngram_stats ns = qw_ngram_get_stats(g);
    CHECK(!wrong, "%d wrong values", wrong);
    CHECK((int) ns.hits == ref_hits, "hits %llu, reference LRU %d", (unsigned long long) ns.hits, ref_hits);
    // batches of 16 rows with repeats and shared pages
    for (int it = 0; it < 2000; it++) {
        uint32_t rows[16];
        for (int i = 0; i < 16; i++) rows[i] = i && rnd() % 4 == 0 ? rows[rnd() % (uint32_t) i] : rnd() % NG_ROWS;
        qw_ngram_fetch(g, rows, 16, out);
        for (int i = 0; i < 16; i++) for (int j = 0; j < NG_DIM; j++) wrong += out[i * NG_DIM + j] != (float) (rows[i] * NG_DIM + j);
    }
    CHECK(!wrong, "%d wrong values in batched fetches", wrong);
    printf("  20000 single fetches match a reference LRU (%d hits), 2000 batches with repeats: %s\n", ref_hits, OK());
    qw_ngram_close(g);
    json_free(m.manifest);
}

// ---------------------------------------------------------------- self-tuner

static void test_tuner(void) {
    printf("self-tuner\n");
    const int section_start = failures;
    static qw_tune a, b;   // ~8 KB each
    qw_tune_init(&a);
    snprintf(a.cpu, sizeof a.cpu, "Some CPU \"X\" @ 3GHz");
    a.threads = 6;
    a.thread_gbs = 41.25;
    const char *odd = "C:\\Users\\Zo\xc3\xab \"q\"\\model\ttab";
    const size_t G = (size_t) 1 << 30;
    qw_tune_gen g = { .budget = 7 * G, .mtp_max = 2, .prefetch = 0, .tok_s = 9.5 };
    snprintf(g.model, sizeof g.model, "%s", odd);
    qw_tune_put(&a, &g);
    g.budget = 16 * G; g.mtp_max = 3; g.prefetch = 1; g.tok_s = 12.25;
    qw_tune_put(&a, &g);
    g.budget = 15 * G / 2; g.mtp_max = 1; g.prefetch = 0; g.tok_s = 8.0;   // 7.5G: replaces the 7G result
    qw_tune_put(&a, &g);
    CHECK(a.ngen == 2 && a.gen[0].budget == 16 * G && a.gen[1].budget == 15 * G / 2 && a.gen[1].mtp_max == 1,
          "replacing a close budget: %d results, [0] %zu, [1] %zu", a.ngen, a.gen[0].budget, a.gen[1].budget);
    const qw_tune_gen *f1 = qw_tune_find(&a, odd, 72 * G / 10), *f2 = qw_tune_find(&a, odd, 15 * G);
    CHECK(f1 && f1->mtp_max == 1 && f2 && f2->mtp_max == 3, "find by budget");
    CHECK(!qw_tune_find(&a, odd, 11 * G) && !qw_tune_find(&a, "/other", 16 * G) && !qw_tune_find(&a, odd, 0), "found a result that does not apply");

    char path[400];
    snprintf(path, sizeof path, "%s" QW_PATH_SEP "sub" QW_PATH_SEP "tune.json", tmpdir);
    CHECK(!qw_tune_save(&a, path), "cannot save %s", path);
    CHECK(!qw_tune_load(&b, path), "cannot load %s", path);
    CHECK(!strcmp(a.cpu, b.cpu) && b.ngen == 2 && !strcmp(b.gen[0].model, odd) && !strcmp(b.gen[1].model, odd),
          "strings changed: [%s] %d [%s]", b.cpu, b.ngen, b.gen[0].model);
    CHECK(b.threads == 6 && fabs(b.thread_gbs - 41.25) < 1e-9, "numbers changed: %d %g", b.threads, b.thread_gbs);
    for (int i = 0; i < 2 && b.ngen == 2; i++)
        CHECK(b.gen[i].budget == a.gen[i].budget && b.gen[i].mtp_max == a.gen[i].mtp_max && b.gen[i].prefetch == a.gen[i].prefetch &&
              fabs(b.gen[i].tok_s - a.gen[i].tok_s) < 1e-9, "result %d changed: %zu %d %d %g", i, b.gen[i].budget, b.gen[i].mtp_max, b.gen[i].prefetch, b.gen[i].tok_s);
    // full: the oldest goes
    for (int i = 0; i < QW_TUNE_MAX_GEN; i++) {
        snprintf(g.model, sizeof g.model, "/m%d", i);
        g.budget = 8 * G;
        qw_tune_put(&a, &g);
    }
    CHECK(a.ngen == QW_TUNE_MAX_GEN && !strcmp(a.gen[0].model, "/m0") && !qw_tune_find(&a, odd, 15 * G / 2), "dropping the oldest: %d results", a.ngen);
    // a saved empty list, and a version 1 file (one result at the top level) still read
    qw_tune_init(&a);
    a.threads = 3;
    CHECK(!qw_tune_save(&a, path) && !qw_tune_load(&b, path) && b.threads == 3 && b.ngen == 0, "empty result list");
    FILE *f = fopen(path, "wb");
    fputs("{\"version\": 1, \"cpu\": \"C\", \"threads\": 4, \"thread_gbs\": 1.5, \"model\": \"/m\", \"budget\": 100, "
          "\"mtp_max\": 1, \"prefetch\": 0, \"tok_s\": 3}", f);
    fclose(f);
    CHECK(!qw_tune_load(&b, path) && b.threads == 4 && b.ngen == 1 && b.gen[0].budget == 100 && b.gen[0].mtp_max == 1, "version 1 file");
    f = fopen(path, "wb");
    fputs("{\"version\": 1, \"cpu\": \"C\", \"threads\": 4, \"model\": \"\", \"budget\": 0, \"mtp_max\": -1, \"prefetch\": -1}", f);
    fclose(f);
    CHECK(!qw_tune_load(&b, path) && b.threads == 4 && b.ngen == 0, "version 1 file without generation results");
    // a file that is not ours, or from another version, reads as "not measured"
    f = fopen(path, "wb");
    fputs("{\"version\": 99, \"threads\": 4}", f);
    fclose(f);
    CHECK(qw_tune_load(&b, path) && b.threads == 0 && b.ngen == 0, "accepted another version");
    f = fopen(path, "wb");
    fputs("{\"version\": 2, \"threads\": 4, \"results\": [{\"mtp_ma", f);
    fclose(f);
    CHECK(qw_tune_load(&b, path) && b.threads == 0 && b.ngen == 0, "accepted a cut-off file");
    remove(path);
    snprintf(path, sizeof path, "%s" QW_PATH_SEP "sub", tmpdir);
#ifdef _WIN32
    RemoveDirectoryA(path);
#else
    rmdir(path);
#endif
    printf("  tune.json: results per budget, round trip, version 1, other versions, cut-off files: %s\n", OK());

    const int s2 = failures;
    qw_cpu_init_kernels(0);
    double gbs = 0;
    const double t0 = qw_time();
    const int n = qw_tune_threads(0, &gbs);
    CHECK(n >= 1 && n <= qw_cpu_physical_count() && gbs > 0, "threads %d, %.1f GB/s", n, gbs);
    // the pool starts again afterwards, as the engine does
    qw_pool_init(2);
    CHECK(qw_pool_size() == 2, "pool size %d after the tuner", qw_pool_size());
    qw_pool_shutdown();
    printf("  thread measurement picks %d of %d cores (%.1f GB/s, %.1fs): %s\n", n, qw_cpu_physical_count(), gbs, qw_time() - t0,
           failures == s2 ? "ok" : "FAILED (see above)");
}

// ---------------------------------------------------------------- Ctrl-C and line input

static void test_read_line(void) {
    printf("line input and Ctrl-C\n");
    section_start = failures;
    char path[512];
    snprintf(path, sizeof path, "%s/lines.txt", tmpdir);
    FILE *f = fopen(path, "wb");
    fputs("short\n", f);
    for (int i = 0; i < 100000; i++) fputc('a' + i % 26, f);   // one 100 KB line (the old limit was 16 KB)
    fputs("\ncrlf line\r\n\nlast line without newline", f);
    fclose(f);
    f = fopen(path, "rb");
    char *line = NULL;
    size_t cap = 0;
    CHECK(qw_read_line(f, &line, &cap) == 5 && !strcmp(line, "short"), "short line");
    CHECK(qw_read_line(f, &line, &cap) == 100000 && line[99999] == 'a' + 99999 % 26, "100 KB line read as one");
    CHECK(qw_read_line(f, &line, &cap) == 9 && !strcmp(line, "crlf line"), "CR LF line");
    CHECK(qw_read_line(f, &line, &cap) == 0 && !line[0], "empty line");
    CHECK(qw_read_line(f, &line, &cap) == 25 && !strcmp(line, "last line without newline"), "last line");
    CHECK(qw_read_line(f, &line, &cap) == -1, "end of input");
    fclose(f);
    free(line);

    double t = qw_time() + 0.05;
    qw_sleep_until(t);
    CHECK(qw_time() >= t, "qw_sleep_until woke early");
}

#ifdef _WIN32

// In a child with a console of its own (hidden): the first Ctrl-C interrupts a console read on the main
// thread and only sets the flag; the second ends the process the default way (STATUS_CONTROL_C_EXIT).
static void send_ctrl_c(void *arg) {
    (void) arg;
    Sleep(200);
    GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0);   // every process on this console: the child alone
}

static int ctrl_c_child(const char *result_path) {
    if (!freopen("CONIN$", "r", stdin)) return 3;   // the child's own console, not a pipe
    qw_interrupt_install();
    qw_thread *th = qw_thread_start(send_ctrl_c, NULL);
    char *line = NULL;
    size_t cap = 0;
    const long n = qw_read_line(stdin, &line, &cap);   // nobody types: only Ctrl-C ends this
    FILE *f = fopen(result_path, "wb");
    if (!f) return 4;
    fputc(n == -1 && qw_interrupted() ? 'A' : 'B', f);
    fclose(f);
    qw_thread_join(th);
    GenerateConsoleCtrlEvent(CTRL_C_EVENT, 0);   // second Ctrl-C: the default handler ends the process
    Sleep(5000);
    return 0;   // not reached
}

static void test_interrupt(void) {
    char exe[MAX_PATH], cmd[2 * MAX_PATH + 64], result[512];
    snprintf(result, sizeof result, "%s\\ctrl_c_result.txt", tmpdir);
    GetModuleFileNameA(NULL, exe, sizeof exe);
    snprintf(cmd, sizeof cmd, "\"%s\" --ctrl-c-child \"%s\"", exe, result);
    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    memset(&si, 0, sizeof si);
    si.cb = sizeof si;
    fflush(stdout);
    if (!CreateProcessA(exe, cmd, NULL, NULL, FALSE, CREATE_NO_WINDOW, NULL, NULL, &si, &pi)) {
        CHECK(0, "cannot start the Ctrl-C child (error %lu)", GetLastError());
        return;
    }
    DWORD code = 0;
    if (WaitForSingleObject(pi.hProcess, 10000) != WAIT_OBJECT_0) {   // a missed Ctrl-C leaves the read blocked
        TerminateProcess(pi.hProcess, 99);
        WaitForSingleObject(pi.hProcess, INFINITE);
    }
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    int got = '?';
    FILE *f = fopen(result, "rb");
    if (f) { got = fgetc(f); fclose(f); }
    CHECK(got == 'A', "first Ctrl-C did not interrupt the console read (child said '%c', exit code %#lx)", got, code);
    CHECK(code == 0xC000013A, "second Ctrl-C did not end the process (exit code %#lx)", code);
    printf("  lines of any length, CR LF, end of input; Ctrl-C interrupts a read, twice ends the process: %s\n",
           OK());
}

static int make_tmpdir(void) {
    char base[MAX_PATH];
    if (!GetTempPathA(sizeof base, base)) return 0;
    snprintf(tmpdir, sizeof tmpdir, "%sqwen4-units-%lu-%lu", base, GetCurrentProcessId(), GetTickCount());
    return CreateDirectoryA(tmpdir, NULL) != 0;
}

static void remove_tmpdir(void) {   // the tests leave only files in it
    char pat[300], p[600];
    snprintf(pat, sizeof pat, "%s\\*", tmpdir);
    WIN32_FIND_DATAA d;
    HANDLE h = FindFirstFileA(pat, &d);
    if (h != INVALID_HANDLE_VALUE) {
        do {
            if (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
            snprintf(p, sizeof p, "%s\\%s", tmpdir, d.cFileName);
            DeleteFileA(p);
        } while (FindNextFileA(h, &d));
        FindClose(h);
    }
    RemoveDirectoryA(tmpdir);
}

#else

static void send_sigint(void *arg) {
    (void) arg;
    struct timespec ts = { 0, 200 * 1000000L };
    nanosleep(&ts, NULL);
    kill(getpid(), SIGINT);   // process-wide: must reach the main thread, not this one
}

// In a child: the first Ctrl-C (sent from a worker thread) interrupts a blocking read on the main
// thread and only sets the flag; the second ends the process by SIGINT.
static void test_interrupt(void) {
    int status_pipe[2];
    if (pipe(status_pipe)) { CHECK(0, "pipe"); return; }
    fflush(stdout);
    const pid_t pid = fork();
    if (pid == 0) {
        alarm(5);   // a missed signal would leave the read blocked: SIGALRM ends the child instead
        int in[2];
        if (pipe(in)) _exit(3);
        FILE *r = fdopen(in[0], "r");
        qw_interrupt_install();
        qw_thread *th = qw_thread_start(send_sigint, NULL);
        char *line = NULL;
        size_t cap = 0;
        const long n = qw_read_line(r, &line, &cap);   // nothing is ever written: only Ctrl-C ends this
        const char ok = n == -1 && qw_interrupted() ? 'A' : 'B';
        if (write(status_pipe[1], &ok, 1) != 1) _exit(4);
        qw_thread_join(th);
        raise(SIGINT);   // second Ctrl-C: the default action ends the process
        _exit(0);        // not reached
    }
    close(status_pipe[1]);
    char got = 0;
    if (read(status_pipe[0], &got, 1) != 1) got = '?';
    close(status_pipe[0]);
    int st = 0;
    waitpid(pid, &st, 0);
    CHECK(got == 'A', "first Ctrl-C did not interrupt the read on the main thread (child said '%c')", got);
    CHECK(WIFSIGNALED(st) && WTERMSIG(st) == SIGINT, "second Ctrl-C did not end the process (status %#x)", st);
    printf("  lines of any length, CR LF, end of input; Ctrl-C interrupts a read, twice ends the process: %s\n",
           OK());
}

static int make_tmpdir(void) {
    snprintf(tmpdir, sizeof tmpdir, "%s/qwen4-units-XXXXXX", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp");
    return mkdtemp(tmpdir) != NULL;
}

static void remove_tmpdir(void) {
    char cmd[300];
    snprintf(cmd, sizeof cmd, "rm -rf '%s'", tmpdir);
    if (system(cmd)) {}
}

#endif

// MTP verify requests: the certain token's experts count at once; a draft token's only when commit keeps it
static void test_experts_spec(void) {
    section_start = failures;
    make_expert_model();
    xm.hp.n_expert_used = 2;   // entries per token in the request below
    qw_experts *x = open_experts(8, 0);
    // three tokens of two experts: token 0 {1, 2} (certain), draft 1 {3, 1}, draft 2 {4, 5}
    const int ids[6] = { 1, 2, 3, 1, 4, 5 };
    qw_experts_request_spec(x, 0, ids, 6, 2);
    for (int i = 0; i < 6; i++) CHECK(blob_ok(qw_experts_get(x, 0, ids[i]), 0, ids[i]), "spec blob content");
    qw_experts_release(x, 0);
    CHECK(qw_experts_count(x, 0, 1) == 1 && qw_experts_count(x, 0, 2) == 1 && qw_experts_count(x, 0, 3) == 0,
          "before commit: counts %g %g %g (want 1 1 0)", qw_experts_count(x, 0, 1), qw_experts_count(x, 0, 2), qw_experts_count(x, 0, 3));
    qw_experts_commit(x, 2);   // token 0 and draft 1 kept, draft 2 rejected
    CHECK(qw_experts_count(x, 0, 1) == 2 && qw_experts_count(x, 0, 3) == 1, "after commit: expert 1 %g, 3 %g (want 2, 1)",
          qw_experts_count(x, 0, 1), qw_experts_count(x, 0, 3));
    CHECK(qw_experts_count(x, 0, 4) == 0 && qw_experts_count(x, 0, 5) == 0, "rejected draft counted: %g %g",
          qw_experts_count(x, 0, 4), qw_experts_count(x, 0, 5));
    qw_experts_commit(x, 3);   // nothing held any more: a second commit adds nothing
    CHECK(qw_experts_count(x, 0, 4) == 0 && qw_experts_count(x, 0, 1) == 2, "second commit changed counts");
    // a plain request after a verify does not commit the old drafts
    qw_experts_request_spec(x, 0, ids, 6, 2);
    qw_experts_release(x, 0);
    qw_experts_request(x, 0, ids, 2);
    qw_experts_release(x, 0);
    qw_experts_commit(x, 3);
    CHECK(qw_experts_count(x, 0, 4) == 0, "a later request must drop the held draft uses (count %g)", qw_experts_count(x, 0, 4));
    qw_experts_close(x);
    xm.hp.n_expert_used = 0;
    printf("  MTP verify: drafts' experts count only when accepted: %s\n", OK());
}

// the four-sweep DeltaNet step as it was before qw_dn_step fused it per row (reference for memcmp)
static void dn_step_4sweep(int S, const float *Msrc, float *M, const float *q, const float *k, const float *v,
                           float beta, float decay, float *out) {
    float delta[256];
    for (int i = 0; i < S * S; i++) M[i] = Msrc[i] * decay;
    const qw_dot_fn dot = qw_k.dot[QW_F32];
    for (int r = 0; r < S; r++) delta[r] = (v[r] - dot(S, M + (size_t) r * S, k)) * beta;
    for (int r = 0; r < S; r++) {
        float *row = M + (size_t) r * S;
        const float d = delta[r];
        for (int i = 0; i < S; i++) row[i] = fmaf(k[i], d, row[i]);
    }
    if (out) {
        const float scale = 1.0f / sqrtf((float) S);
        for (int r = 0; r < S; r++) out[r] = dot(S, M + (size_t) r * S, q) * scale;
    }
}

static void test_dn_step(void) {
    section_start = failures;
    const int S = 128;
    const size_t n = (size_t) S * S;
    float *src = malloc(n * sizeof(float)), *a = malloc(n * sizeof(float)), *b = malloc(n * sizeof(float));
    float q[128], k[128], v[128], oa[128], ob[128];
    uint32_t seed = 12345;
    #define RNDF() ((seed = seed * 1664525u + 1013904223u), ((float) (seed >> 8) / 16777216.0f - 0.5f))
    for (size_t i = 0; i < n; i++) src[i] = RNDF() * 4.0f;
    for (int i = 0; i < S; i++) { q[i] = RNDF(); k[i] = RNDF() * 0.2f; v[i] = RNDF() * 3.0f; }
    qw_kernels saved = qw_k, tables[2];
    qw_kernels_init_scalar(&tables[0]);
    const int nt = qw_cpu_has_avx2() ? 2 : 1;
    if (nt == 2) qw_kernels_init_avx2(&tables[1]);
    for (int tb = 0; tb < nt; tb++) {
        qw_k = tables[tb];
        // separate source, then in place (as for every token after the first), with and without out
        for (int inplace = 0; inplace < 2; inplace++) {
            if (inplace) { memcpy(a, src, n * sizeof(float)); memcpy(b, src, n * sizeof(float)); }
            for (int step = 0; step < 3; step++) {   // three tokens in a row: the state carries
                dn_step_4sweep(S, inplace || step ? a : src, a, q, k, v, 0.7f + 0.1f * step, 0.95f, step == 1 ? NULL : oa);
                qw_dn_step(S, inplace || step ? b : src, b, q, k, v, 0.7f + 0.1f * step, 0.95f, step == 1 ? NULL : ob);
                CHECK(!memcmp(a, b, n * sizeof(float)), "dn_step state differs (%s, in place %d, step %d)", qw_k.name, inplace, step);
                if (step != 1) CHECK(!memcmp(oa, ob, sizeof oa), "dn_step out differs (%s, in place %d, step %d)", qw_k.name, inplace, step);
            }
        }
    }
    #undef RNDF
    qw_k = saved;
    free(src); free(a); free(b);
    printf("  DeltaNet step, one sweep per row against four sweeps: bit-identical (scalar%s): %s\n", nt == 2 ? ", avx2" : "", OK());
}

// qw_matmul_multi against one qw_matmul per matrix: bit-identical outputs, mixed weight types (two vector
// types share the scratch), several token counts, strided outputs, on a pool of 4 threads
static void test_matmul_multi(void) {
    section_start = failures;
    const int cols = 512, n = 5;
    const int types[5] = { QW_Q8_0, QW_Q4_K, QW_IQ4_NL, QW_Q6_K, QW_Q4_K };
    const int rows[5] = { 100, 7, 33, 260, 5 };
    qw_mat W[5];
    const qw_mat *wp[5];
    for (int i = 0; i < n; i++) {
        const size_t rb = qw_row_bytes(types[i], cols);
        uint8_t *d = malloc(rb * (size_t) rows[i]);
        for (size_t b = 0; b < rb * (size_t) rows[i]; b++) d[b] = (uint8_t) rnd();
        // sane fp16 scales in every block
        const int bs = qw_type_bytes(types[i]), nblk = (int) (rb * (size_t) rows[i] / (size_t) bs);
        const int doff = types[i] == QW_Q6_K ? 208 : 0;
        for (int k = 0; k < nblk; k++) {
            const qw_f16 s = qw_f32_to_f16(0.001f + 0.0001f * (float) (rnd() % 100));
            memcpy(d + (size_t) k * bs + doff, &s, 2);
            if (types[i] == QW_Q4_K) memcpy(d + (size_t) k * bs + 2, &s, 2);
        }
        W[i] = (qw_mat) { types[i], rows[i], cols, rb, d };
        wp[i] = &W[i];
    }
    qw_cpu_init_kernels(0);
    qw_pool_init(4);
    const int Ts[4] = { 1, 3, 4, 9 };
    float *X = malloc(sizeof(float) * 9 * cols);
    for (int i = 0; i < 9 * cols; i++) X[i] = (float) (rnd() % 20001) / 10000.0f - 1.0f;
    uint8_t *scratch = malloc(1u << 20);
    const int counts[3] = { 1, 2, 5 };   // one alone (from the middle of the list), two, all five
    for (int ti = 0; ti < 4; ti++)
        for (int ci = 0; ci < 3; ci++) {
            const int T = Ts[ti], k = counts[ci], first = k == 1 ? 3 : 0;
            float *ya[5], *yb[5];
            int ld[5];
            for (int i = 0; i < k; i++) {
                const int m = first + i;
                ld[i] = rows[m] + 3;
                ya[i] = calloc((size_t) T * ld[i], sizeof(float));
                yb[i] = calloc((size_t) T * ld[i], sizeof(float));
                qw_matmul(&W[m], X, T, cols, ya[i], ld[i], scratch);
            }
            qw_matmul_multi(k, wp + first, X, T, cols, yb, ld, scratch);
            for (int i = 0; i < k; i++) {
                CHECK(!memcmp(ya[i], yb[i], sizeof(float) * (size_t) T * ld[i]), "matmul_multi: %d matrices, #%d differs at T=%d", k, i, T);
                free(ya[i]); free(yb[i]);
            }
        }
    qw_pool_shutdown();
    for (int i = 0; i < n; i++) free((void *) W[i].data);
    free(X); free(scratch);
    printf("  matmul of several matrices in one dispatch: bit-identical to one matmul each (%s): %s\n", qw_k.name, OK());
}

int main(int argc, char **argv) {
    qw_platform_init();
#ifdef _WIN32
    if (argc == 3 && !strcmp(argv[1], "--ctrl-c-child")) return ctrl_c_child(argv[2]);
#else
    (void) argc; (void) argv;
#endif
    if (!make_tmpdir()) { perror("cannot make a temporary folder"); return 1; }
    _Static_assert(QW_MTP_MAX + 1 < QW_STREAM_MIN_T, "an MTP verify pass stays below the prefill threshold");
    test_sampler();
    test_chat_format();
    test_json();
    test_experts_lifetime();
    test_experts();
    test_experts_spec();
    test_dn_step();
    test_matmul_multi();
    test_ngram();
    test_tuner();
    test_read_line();
    test_interrupt();
    remove_tmpdir();
    printf(failures ? "FAILED (%d)\n" : "all unit tests passed\n", failures);
    return failures != 0;
}
