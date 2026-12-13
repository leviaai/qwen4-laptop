// qwen4: command-line front end. Built for plain x86-64; checks the CPU before anything else.
//
//   qwen4 [run]  -m MODEL_DIR -p "prompt"          one-shot answer (chat template applied)
//   qwen4 chat   -m MODEL_DIR                      interactive terminal chat
//   qwen4 bench  -m MODEL_DIR                      prompt + generation speed
//   qwen4 tokenize -m MODEL_DIR -f FILE            print token ids
//
// Common options: --ram-budget 8G, --io-limit 500M, -t THREADS, -n N, --temp T, --raw, --effort off|low|high
// Developer options: --tokens FILE.i32 (raw token ids), --dump DIR (intermediate tensors of the prompt),
//                    --out-tokens FILE (write generated ids), --mmap, --scalar
#include <math.h>
#include "decode.h"
#include "bench_prompt.h"   // generated from bench/prompt.txt into the build folder
#include "version.h"        // QW_VERSION, from git describe
#include "common.h"
#include "cpu.h"
#include "experts.h"
#include "kernels.h"
#include "model.h"
#include "ngram.h"
#include "platform.h"
#include "sampler.h"
#include "tokenizer.h"
#include "tuner.h"

typedef struct {
    const char *cmd, *model_dir, *prompt, *prompt_file, *tokens_file, *dump_dir, *out_tokens, *system, *effort, *teacher, *kld_base;
    int n_gen, threads, ctx, raw, force_mmap, scalar, verbose, batch, no_stream, kld_chunks, bos, prefetch, mtp_max, no_warm;
    int mtp_set, prefetch_set, no_tune, retune;   // set on the command line (they win over tune.json); tuner switches
    float mtp_conf;
    size_t ram_budget;
    double io_limit;
    qw_sampler_params sp;
} opts;

static size_t parse_size(const char *s) {
    char *end;
    double v = strtod(s, &end);
    switch (*end) {
        case 'k': case 'K': v *= 1024; break;
        case 'm': case 'M': v *= 1024 * 1024; break;
        case 'g': case 'G': v *= 1024.0 * 1024 * 1024; break;
    }
    return (size_t) v;
}

static void usage(void) {
    fprintf(stderr,
        "usage: qwen4 [run|chat|bench|tune|doctor|tokenize|kld] [options]\n"
        "  -m DIR            packed model folder (default: $QWEN4_MODEL or ~/.qwen4/model)\n"
        "  -p TEXT           prompt;  -f FILE  prompt from a file\n"
        "  -n N              tokens to generate (default 512)\n"
        "  --temp T          temperature (default 0.7; 0 = greedy)   --top-k K  --top-p P  --min-p P  --seed S\n"
        "  --effort E        reasoning effort: off (default), low, high, xhigh\n"
        "  --system TEXT     system message\n"
        "  --raw             no chat template: the prompt is sent as is\n"
        "  -t N              threads (default: measured on the first run, see tune)\n"
        "  --ram-budget SIZE cap all RAM the engine allocates (e.g. 8G); experts beyond it stream from the SSD\n"
        "  --io-limit RATE   cap SSD read speed (e.g. 500M) to simulate slower disks\n"
        "  --no-mtp          turn off MTP speculative decoding (on by default: same output, fewer passes;\n"
        "                    turn it off on slow disks, about 1 GB/s or less)\n"
        "  --mtp-max K       draft up to K tokens per pass (default 3, max 6)   --mtp-conf P  draft only while p(top-1) >= P (0.65)\n"
        "  --no-warm         do not preload the experts that were hot in the last run (cold benchmarks)\n"
        "  --prefetch        read the next layer's predicted experts early (off by default: slower on the SSDs measured so far)\n"
        "  --ctx N           context length (default 8192, max 32768)\n"
        "  tune              measure this machine again: threads and MTP drafts (the first run of\n"
        "                    run, chat or bench does it once; saved in tune.json; options above still win)\n"
        "  --no-tune         use the built-in defaults instead of tune.json (also QWEN4_NO_TUNE=1)\n");
    exit(1);
}

static void parse(opts *o, int argc, char **argv) {
    memset(o, 0, sizeof *o);
    o->cmd = "run";
    o->n_gen = 512;
    o->ctx = 8192;
    o->effort = "off";
    o->sp.temperature = 0.7f;
    o->sp.top_k = 20;
    o->sp.top_p = 0.8f;
    o->sp.repeat_penalty = 1.0f;
    o->sp.presence_penalty = 0.0f;
    o->batch = 512;
    o->mtp_max = 3;   // MTP on by default (--no-mtp for slow disks)
    o->mtp_conf = 0.65f;
    o->bos = -1;
    int i = 1;
    if (argc > 1 && argv[1][0] != '-') o->cmd = argv[i++];
    for (; i < argc; i++) {
        const char *a = argv[i];
#define NEXT() (i + 1 < argc ? argv[++i] : (usage(), ""))
        if (!strcmp(a, "-m")) o->model_dir = NEXT();
        else if (!strcmp(a, "-p")) o->prompt = NEXT();
        else if (!strcmp(a, "-f")) o->prompt_file = NEXT();
        else if (!strcmp(a, "-n")) o->n_gen = atoi(NEXT());
        else if (!strcmp(a, "-t")) o->threads = atoi(NEXT());
        else if (!strcmp(a, "--ctx")) o->ctx = atoi(NEXT());
        else if (!strcmp(a, "--temp")) o->sp.temperature = (float) atof(NEXT());
        else if (!strcmp(a, "--top-k")) o->sp.top_k = atoi(NEXT());
        else if (!strcmp(a, "--top-p")) o->sp.top_p = (float) atof(NEXT());
        else if (!strcmp(a, "--min-p")) o->sp.min_p = (float) atof(NEXT());
        else if (!strcmp(a, "--repeat-penalty")) o->sp.repeat_penalty = (float) atof(NEXT());
        else if (!strcmp(a, "--presence-penalty")) o->sp.presence_penalty = (float) atof(NEXT());
        else if (!strcmp(a, "--seed")) o->sp.seed = (uint64_t) strtoull(NEXT(), NULL, 10);
        else if (!strcmp(a, "--greedy")) o->sp.temperature = 0;
        else if (!strcmp(a, "--effort")) o->effort = NEXT();
        else if (!strcmp(a, "--system")) o->system = NEXT();
        else if (!strcmp(a, "--raw")) o->raw = 1;
        else if (!strcmp(a, "--ram-budget")) o->ram_budget = parse_size(NEXT());
        else if (!strcmp(a, "--io-limit")) o->io_limit = (double) parse_size(NEXT());
        else if (!strcmp(a, "--tokens")) o->tokens_file = NEXT();
        else if (!strcmp(a, "--dump")) o->dump_dir = NEXT();
        else if (!strcmp(a, "--out-tokens")) o->out_tokens = NEXT();
        else if (!strcmp(a, "--teacher")) o->teacher = NEXT();
        else if (!strcmp(a, "--kld-base")) o->kld_base = NEXT();
        else if (!strcmp(a, "--chunks")) o->kld_chunks = atoi(NEXT());
        else if (!strcmp(a, "--bos")) o->bos = atoi(NEXT());
        else if (!strcmp(a, "--mmap")) o->force_mmap = 1;
        else if (!strcmp(a, "--no-prefetch")) { o->prefetch = 0; o->prefetch_set = 1; }
        else if (!strcmp(a, "--prefetch")) { o->prefetch = 1; o->prefetch_set = 1; }
        else if (!strcmp(a, "--mtp")) { o->mtp_max = o->mtp_max ? o->mtp_max : 3; o->mtp_set = 1; }
        else if (!strcmp(a, "--no-mtp")) { o->mtp_max = 0; o->mtp_set = 1; }
        else if (!strcmp(a, "--no-warm")) o->no_warm = 1;
        else if (!strcmp(a, "--mtp-max")) { o->mtp_max = atoi(NEXT()); o->mtp_set = 1; }
        else if (!strcmp(a, "--no-tune")) o->no_tune = 1;
        else if (!strcmp(a, "--retune")) o->retune = 1;
        else if (!strcmp(a, "--mtp-conf")) o->mtp_conf = (float) atof(NEXT());
        else if (!strcmp(a, "--scalar")) o->scalar = 1;
        else if (!strcmp(a, "--batch")) o->batch = atoi(NEXT());
        else if (!strcmp(a, "--no-stream")) o->no_stream = 1;
        else if (!strcmp(a, "-v")) o->verbose = 1;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) usage();
        else { fprintf(stderr, "unknown option %s\n", a); usage(); }
#undef NEXT
    }
    if (strcmp(o->effort, "off") && strcmp(o->effort, "low") && strcmp(o->effort, "high") &&
        strcmp(o->effort, "xhigh")) {
        fprintf(stderr, "invalid --effort %s (expected off, low, high or xhigh)\n", o->effort);
        usage();
    }
    if (o->ctx > 32768) o->ctx = 32768;
    if (o->batch < 1) o->batch = 1;
    if (o->batch > QW_MAX_BATCH) o->batch = QW_MAX_BATCH;
}

// ---------------------------------------------------------------- dumps (same format as tools/refdump)

typedef struct { char name[64]; float *data; size_t n, cap; int per; } dump_t;
static struct { dump_t d[1024]; int n; char seen[1024][64]; int seen_n[1024]; int n_seen; } D;

static void dump_tap(void *ud, const char *name, int layer, const float *data, int per, int n_tokens) {
    char base[48], full[64];   // tensor names are short; 48 leaves room for ".N" in full
    if (layer >= 0) snprintf(base, sizeof base, "%s-%d", name, layer); else snprintf(base, sizeof base, "%s", name);
    // repeated names within one forward call get .1, .2 like llama.cpp's graph callbacks
    int k = 0, si = -1;
    for (int i = 0; i < D.n_seen; i++) if (!strcmp(D.seen[i], base)) { si = i; break; }
    if (si < 0) { si = D.n_seen++; snprintf(D.seen[si], 64, "%s", base); D.seen_n[si] = 0; }
    k = D.seen_n[si]++;
    if (k) snprintf(full, sizeof full, "%s.%d", base, k); else snprintf(full, sizeof full, "%s", base);
    dump_t *e = NULL;
    for (int i = 0; i < D.n; i++) if (!strcmp(D.d[i].name, full)) { e = &D.d[i]; break; }
    if (!e) { e = &D.d[D.n++]; memset(e, 0, sizeof *e); snprintf(e->name, 64, "%s", full); e->per = per; }
    size_t need = e->n + (size_t) per * n_tokens;
    if (need > e->cap) {
        // every intermediate of every layer is kept until the end: a long prompt needs tens of GB
        float *p = realloc(e->data, need * 2 * sizeof(float));
        if (!p) QW_DIE("--dump: out of memory at %s after %zu tokens (dump a shorter prompt)", full, e->n / (size_t) per);
        e->data = p;
        e->cap = need * 2;
    }
    memcpy(e->data + e->n, data, sizeof(float) * (size_t) per * n_tokens);
    e->n = need;
    (void) ud;
}

static void route_tap(void *ud, int layer, const int32_t *ids, const float *w, int k, int n_tokens) {
    char name[64];
    float tmp[QW_MAX_BATCH * 8];
    for (int i = 0; i < k * n_tokens; i++) tmp[i] = (float) ids[i];
    snprintf(name, sizeof name, "ffn_moe_topk_f");
    dump_tap(ud, name, layer, tmp, k, n_tokens);
    dump_tap(ud, "ffn_moe_weights_norm", layer, w, k, n_tokens);
}

static void dump_write(const char *dir) {
    char path[1200];
    snprintf(path, sizeof path, "%s/tensors", dir);
    if (qw_mkdirs(path)) QW_DIE("cannot create %s", path);
    snprintf(path, sizeof path, "%s/tensors.tsv", dir);
    FILE *idx = fopen(path, "w");
    for (int i = 0; i < D.n; i++) {
        dump_t *e = &D.d[i];
        snprintf(path, sizeof path, "%s/tensors/%s.bin", dir, e->name);
        FILE *f = fopen(path, "wb");
        fwrite(e->data, sizeof(float), e->n, f);
        fclose(f);
        fprintf(idx, "%s\tf32\t%d\t%zu\t1\t1\ttensors/%s.bin\n", e->name, e->per, e->n / (size_t) e->per, e->name);
        free(e->data);
    }
    fclose(idx);
}

// ---------------------------------------------------------------- engine setup

typedef struct {
    qw_model m;
    qw_ctx *ctx;
    qw_tokenizer *tok;
    float *logits;
    qw_dec *dec;
    char hot_path[1100];   // warm-start file ("" = do not save)
} engine;

static const char *model_dir(const opts *o, char *buf, size_t n) {
    const char *dir = o->model_dir ? o->model_dir : getenv("QWEN4_MODEL");
    if (!dir) {
        char app[1000];   // leaves room for "/model" in the callers' 1024-byte buffer
        if (!qw_app_dir(app, sizeof app)) snprintf(app, sizeof app, ".");
        snprintf(buf, n, "%s" QW_PATH_SEP "model", app);
        dir = buf;
    }
    return dir;
}

static size_t file_size(const char *dir, const char *name) {
    char p[1200];
    snprintf(p, sizeof p, "%s/%s", dir, name);
    const int64_t s = qw_path_size(p);
    return s < 0 ? 0 : (size_t) s;
}

static size_t model_bytes(const char *dir) {
    return file_size(dir, "backbone.bin") + file_size(dir, "experts.bin") + file_size(dir, "ngram.bin");
}

// Without --ram-budget: keep everything memory-mapped when the whole model fits in free RAM with room
// to spare, otherwise stream experts and n-gram rows from the SSD within what is free, minus a margin:
// 1 GB on Linux, 1.5 GB on Windows, whose desktop and memory compression move "free" around more. Windows
// was 2 GB; each GB of expert cache is worth ~5% speed on a laptop (PROGRESS.md, 11 Dec).
static size_t auto_budget(const char *dir) {
#ifdef _WIN32
    const size_t margin = 3ull << 29;   // 1.5 GB
#else
    const size_t margin = 1ull << 30;
#endif
    const size_t avail = qw_mem_available(), need = model_bytes(dir) + (2ull << 30);
    if (!avail || avail >= need) return 0;
    return avail > margin + (2ull << 30) ? avail - margin : avail;
}

// ---------------------------------------------------------------- self-tuner (tuner.h)

static qw_tune g_tune;
static char g_tune_path[1100];
static int g_tune_gen;          // measure MTP and prefetch once the model is loaded
static qw_tune_gen g_tune_now;   // the MTP/prefetch result in use (found in tune.json or measured)
static int g_tune_have;

// greedy tokens per second over one slice of the benchmark document, from a fresh context
static double tune_run(engine *e, qw_sampler *smp, const int32_t *toks, int n, int slice, int k, int prefetch, int batch) {
    enum { SLICE = 48, GEN = 32 };
    qw_ctx_reset(e->ctx);
    qw_dec_reset(e->dec);
    qw_dec_set_mtp(e->dec, k);
    qw_ctx_set_prefetch(e->ctx, prefetch);
    const int off = n > SLICE ? (slice * SLICE) % (n - SLICE) : 0;
    if (qw_dec_feed(e->dec, toks + off, QW_MIN(SLICE, n), batch) < 0) QW_DIE("forward failed");
    const double t0 = qw_time();
    int ng = 0;
    while (ng < GEN) {
        int32_t buf[QW_DEC_MAX_OUT];
        const int got = qw_dec_next(e->dec, smp, buf, QW_MIN(GEN - ng, QW_DEC_MAX_OUT), NULL, NULL);
        if (got < 0) QW_DIE("forward failed");
        ng += got;
    }
    return ng / (qw_time() - t0);
}

// Short greedy generations with MTP at 3 drafts and off, each on another slice of the benchmark document
// so that its experts are not all cached already, in the order 3, 0, 0, 3: the expert cache warming up
// over the runs (or any other drift) favours neither. 1 or 2 drafts were never the best on any machine
// measured, and prefetch never paid (two server SSDs, a laptop NVMe), so neither is measured: five short
// runs in all (a few minutes on a laptop at ~3 tok/s, instead of 8-9 with fifteen).
static void tune_generation(engine *e, const opts *o, const char *dir, size_t budget, int streaming) {
    (void) streaming;
    g_tune_gen = 0;
    fprintf(stderr, "qwen4: measuring generation with this disk and RAM budget (once; a few minutes)\n");
    const int cap = (int) strlen(qw_bench_prompt) + 16;
    int32_t *toks = malloc(sizeof(int32_t) * (size_t) cap);
    const int n = qw_tokenize(e->tok, qw_bench_prompt, 0, toks, cap);
    qw_sampler_params gp = { 0 };
    gp.repeat_penalty = 1.0f;
    qw_sampler *smp = qw_sampler_new(gp, e->m.hp.n_vocab);
    const int kon = QW_MIN(qw_dec_mtp(e->dec), 3);   // 0 when the model has no MTP head
    const int pf = o->prefetch;
    int slice = 0;
    tune_run(e, smp, toks, n, slice++, kon, pf, o->batch);   // warm-up: first reads, threads, cache
    double on = 0, off = 0;
    if (kon > 0) {
        on += tune_run(e, smp, toks, n, slice++, kon, pf, o->batch);
        off += tune_run(e, smp, toks, n, slice++, 0, pf, o->batch);
        off += tune_run(e, smp, toks, n, slice++, 0, pf, o->batch);
        on += tune_run(e, smp, toks, n, slice++, kon, pf, o->batch);
        on /= 2, off /= 2;
        fprintf(stderr, "  MTP %d drafts: %.2f tok/s, off: %.2f tok/s\n", kon, on, off);
    }
    const int k = kon > 0 && on >= off ? kon : 0;
    const double tok_s = k ? on : off;
    // back to a fresh state with the chosen settings
    qw_ctx_reset(e->ctx);
    qw_dec_reset(e->dec);
    qw_dec_set_mtp(e->dec, k);
    qw_ctx_set_prefetch(e->ctx, pf);
    qw_dec_reset_stats(e->dec);
    qw_experts_reset_stats(e->m.experts);
    qw_sampler_free(smp);
    free(toks);
    memset(&g_tune_now, 0, sizeof g_tune_now);
    snprintf(g_tune_now.model, sizeof g_tune_now.model, "%s", dir);
    g_tune_now.budget = budget;
    g_tune_now.mtp_max = k;
    g_tune_now.prefetch = 0;   // not measured (see above); kept in tune.json for older versions
    g_tune_now.tok_s = tok_s;
    g_tune_have = 1;
    qw_tune_put(&g_tune, &g_tune_now);
    if (qw_tune_save(&g_tune, g_tune_path)) fprintf(stderr, "qwen4: cannot write %s\n", g_tune_path);
    fprintf(stderr, "qwen4: using MTP %d drafts (saved in %s)\n", k, g_tune_path);
}

static size_t auto_budget(const char *dir);

// Before the engine starts: threads from tune.json (measured now if missing, or made on another CPU);
// MTP drafts from it when they were measured with this model folder and a similar RAM budget,
// otherwise measured once the model is loaded. Options given on the command line always win.
static void tune_prepare(opts *o) {
    if (!qw_tune_path(g_tune_path, sizeof g_tune_path)) return;
    char cpu[64];
    qw_cpu_brand(cpu, sizeof cpu);
    if (qw_tune_load(&g_tune, g_tune_path) || strcmp(g_tune.cpu, cpu)) {
        qw_tune_init(&g_tune);
        snprintf(g_tune.cpu, sizeof g_tune.cpu, "%s", cpu);
    }
    if (o->retune || !g_tune.threads) {
        fprintf(stderr, "qwen4: measuring this machine (once; `qwen4 tune` measures again)\n");
        const int was = g_tune.threads;
        g_tune.threads = qw_tune_threads(1, &g_tune.thread_gbs);
        if (g_tune.threads != was) g_tune.ngen = 0;   // results measured with another thread count
        fprintf(stderr, "qwen4: using %d threads\n", g_tune.threads);
        if (qw_tune_save(&g_tune, g_tune_path)) fprintf(stderr, "qwen4: cannot write %s\n", g_tune_path);
    }
    if (o->threads <= 0) o->threads = g_tune.threads;
    char defdir[1024];
    const char *dir = model_dir(o, defdir, sizeof defdir);
    const size_t budget = o->ram_budget ? o->ram_budget : o->force_mmap ? 0 : auto_budget(dir);
    const qw_tune_gen *g = o->retune ? NULL : qw_tune_find(&g_tune, dir, budget);
    if (g) {
        g_tune_now = *g;
        g_tune_have = 1;
        if (!o->mtp_set) o->mtp_max = g->mtp_max;
        // prefetch from tune.json is ignored: older versions measured it, too noisily (one box picked
        // "on" against every other measurement); it is off unless --prefetch is given
    } else if (!o->mtp_set) {
        g_tune_gen = 1;   // an MTP option on the command line means "don't measure": tune.json keeps only measured settings
    }
}

typedef struct { const qw_mat *src; qw_mat *dst; int per; } draft_job;
static void draft_task(void *ctx, int task, int thread) {
    (void) thread;
    const draft_job *j = ctx;
    float row[8192];
    const int r1 = QW_MIN(j->src->rows, (task + 1) * j->per);
    for (int r = task * j->per; r < r1; r++) {
        qw_dequant_row(j->src->type, j->src->data + (size_t) r * j->src->row_bytes, row, j->src->cols);
        qw_quantize_iq4_nl(row, (uint8_t *) j->dst->data + (size_t) r * j->dst->row_bytes, j->src->cols);
    }
}
static void build_draft_output(qw_model *m) {
    const qw_mat *o = &m->output;
    if (o->cols % 32 || o->cols > 8192 || o->type == QW_IQ4_NL) return;
    qw_mat d = { QW_IQ4_NL, o->rows, o->cols, qw_row_bytes(QW_IQ4_NL, o->cols), NULL };
    d.data = qw_alloc(d.row_bytes * (size_t) d.rows);
    draft_job j = { o, &d, 256 };
    qw_pool_run(draft_task, &j, (o->rows + j.per - 1) / j.per);
    m->output_draft = d;
}

static void engine_open(engine *e, const opts *o) {
    char defdir[1024];
    const char *dir = model_dir(o, defdir, sizeof defdir);
    double t0 = qw_time();
    size_t budget = o->ram_budget;
    const int auto_b = !budget && !o->force_mmap;   // the budget follows the free RAM (no --ram-budget)
    const size_t avail0 = qw_mem_available();      // before loading: the warning below reports this
    if (auto_b && (budget = auto_budget(dir)))
        fprintf(stderr, "qwen4: %.1f GB of RAM free, the model is %.1f GB: streaming experts from the SSD within %.1f GB (--ram-budget to change)\n",
                qw_mem_available() / 1e9, model_bytes(dir) / 1e9, budget / 1e9);
    const size_t asked = budget;   // tune.json keys on this, the same value tune_prepare looks up
    // an explicit budget limits the loading too; an automatic one is applied once the fixed part is known
    // (below), since it may have to grow to what the engine needs
    if (budget && !auto_b) qw_set_ram_budget(budget);
    // A budget well above the free RAM makes the OS page part of the expert cache out, and a paged-out
    // expert costs more than a fresh SSD read (16G on a 15.6 GB laptop with 6.5 GB free: 0.43 tok/s,
    // 8G: ~2.6). Allowed (the user may be about to close programs), but said.
    if (budget && !auto_b && avail0 && budget > avail0 + (1ull << 30))
        fprintf(stderr, "qwen4: warning: --ram-budget %.1f GB is more than the %.1f GB of RAM free: the system may page "
                        "part of the expert cache out, which is slower than reading experts from the SSD; a budget "
                        "within the free RAM is faster (or leave --ram-budget out)\n", budget / 1e9, avail0 / 1e9);
    if (qw_model_load(&e->m, dir)) exit(1);
    const int nth = o->threads > 0 ? o->threads : qw_cpu_physical_count();
    if (nth > qw_cpu_physical_count())
        fprintf(stderr, "qwen4: warning: %d threads on %d physical cores; the workers spin while they wait, "
                        "so more threads than cores is much slower (measured 2.4x slower at 32 on 16)\n", nth, qw_cpu_physical_count());
    qw_pool_init(nth);

    char path[1200];
    snprintf(path, sizeof path, "%s/tokenizer.bin", dir);
    e->tok = qw_tokenizer_load(path);
    if (!e->tok) QW_DIE("cannot load %s", path);

    if (o->mtp_max > QW_MTP_MAX) QW_DIE("--mtp-max is at most %d", QW_MTP_MAX);
    qw_ctx_params cp = { o->ctx, o->batch, nth, o->mtp_max > 0 };
    e->ctx = qw_ctx_new(&e->m, cp);
    // logits rows: every batch row for kld and dumps; otherwise the last token or an MTP verify (<= 8)
    const int all_rows = o->dump_dir || !strcmp(o->cmd, "kld");
    e->logits = qw_alloc(sizeof(float) * (size_t) e->m.hp.n_vocab * (size_t) (all_rows ? o->batch : 8));

    // MTP drafts read the output matrix once per drafted token: an IQ4_NL copy for them has about half the
    // bytes of the Q8_0 original (laptop, 8G: draft 56 -> 41 ms per pass, the same drafts accepted).
    // It is counted in the budget like any buffer, so the expert cache gives up its 286 MB.
    if (o->mtp_max > 0) build_draft_output(&e->m);

    // RAM plan: the backbone is mapped (counted here), buffers are counted by qw_alloc; the rest of
    // the budget becomes the expert cache. Without a budget, experts are memory-mapped.
    qw_ngram_params np = { 0, 0 };
    qw_experts_params xp = { 0, 0, 2, 1, o->io_limit };
    if (budget && !o->force_mmap) {
        const size_t backbone = e->m.backbone_size - e->m.backbone_sparse;   // what stays in RAM
        const size_t used = qw_allocated_bytes() + backbone;
        const size_t ngram_cache = 16u << 20;   // ~230k cached 72-byte rows
        const size_t margin = 256u << 20;
        const size_t ring = qw_experts_ring_bytes(&e->m);   // the expert bypass ring, for this model's blob size
        const size_t min_cache = 64u << 20;                 // a few dozen cached experts at the least
        // everything but the expert cache; the check and the subtraction use the same sum
        const size_t fixed = used + ngram_cache + margin + ring;
        // An automatic budget below that (little free RAM, as on an 8 GB laptop with a browser open) runs
        // anyway with a modest expert cache: the OS makes room by paging other programs out, which beats
        // refusing to start. An explicit --ram-budget is a limit the user set, so it stays one.
        const size_t auto_cache = 512u << 20;
        if (auto_b && fixed + auto_cache > budget) {
            fprintf(stderr, "qwen4: warning: only %.1f GB of RAM is free, but qwen4 needs %.1f GB: using that; other programs may be "
                            "moved out of RAM, and closing some makes qwen4 faster\n", avail0 / 1e9, (fixed + auto_cache) / 1e9);
            budget = fixed + auto_cache;
        }
        if (fixed + min_cache > budget)
            QW_DIE("--ram-budget %.1f GB is too small: the backbone and buffers alone need %.1f GB", budget / 1e9, (fixed + min_cache) / 1e9);
        np.direct = 1;
        np.cache_bytes = ngram_cache;
        xp.direct = 1;
        xp.cache_bytes = budget - fixed;
        xp.io_threads = 4;
        // the backbone mapping counts against the budget
        qw_set_ram_budget(budget - backbone);
    }
    e->m.experts = qw_experts_open(&e->m, xp);
    e->m.ngram = qw_ngram_open(&e->m, np);
    qw_ctx_set_prefetch(e->ctx, xp.direct && o->prefetch);
    e->dec = qw_dec_new(e->ctx, &e->m, o->mtp_max, o->mtp_conf, e->logits);
    // warm start: per model folder, in the user's cache directory
    e->hot_path[0] = 0;
    char d[1024];
    if (xp.direct && qw_cache_dir(d, sizeof d)) {
        qw_mkdirs(d);
        uint32_t hsh = 2166136261u;
        for (const char *q = dir; *q; q++) hsh = (hsh ^ (uint8_t) *q) * 16777619u;
        snprintf(e->hot_path, sizeof e->hot_path, "%s/hot-%08x.bin", d, hsh);
        const int nw = o->no_warm ? 0 : qw_experts_warm(e->m.experts, e->hot_path);
        if (nw && o->verbose) fprintf(stderr, "qwen4: warming %d experts from the last run\n", nw);
    }
    if (g_tune_gen) tune_generation(e, o, dir, asked, xp.direct);
    if (o->verbose)
        fprintf(stderr, "qwen4: loaded in %.1fs, kernels %s, %d threads, experts %s (%d cache slots), RAM allocated %.2f GB + backbone %.2f GB\n",
                qw_time() - t0, qw_k.name, nth, xp.direct ? "direct" : "mmap", qw_experts_get_stats(e->m.experts).slots,
                qw_allocated_bytes() / 1e9, (e->m.backbone_size - e->m.backbone_sparse) / 1e9);
}

static void engine_close(engine *e) {
    if (e->hot_path[0]) qw_experts_save_hot(e->m.experts, e->hot_path);
    qw_dec_free(e->dec);
    qw_experts_close(e->m.experts);
    qw_ngram_close(e->m.ngram);
    qw_ctx_free(e->ctx);
    qw_tokenizer_free(e->tok);
    qw_model_free(&e->m);
    qw_pool_shutdown();
}

static char *read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) QW_DIE("cannot read %s", path);
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t) n + 1);
    if (fread(s, 1, (size_t) n, f) != (size_t) n) QW_DIE("cannot read %s", path);
    s[n] = 0;
    fclose(f);
    if (len) *len = (size_t) n;
    return s;
}

// process the prompt in batches; returns the last token's logits in e->logits
static void prefill(engine *e, const opts *o, const int32_t *toks, int n, int dump) {
    const int B = o->batch;
    uint8_t want[QW_MAX_BATCH];
    for (int i = 0; i < n; i += B) {
        const int m = QW_MIN(B, n - i);
        for (int t = 0; t < m; t++) want[t] = dump ? 1 : (i + t == n - 1);
        D.n_seen = 0;
        int rc = qw_forward(e->ctx, toks + i, m, e->logits, want);
        if (rc) QW_DIE("forward failed (%d) at token %d", rc, i);
        if (dump) {
            // per-position argmax of this batch
            static int32_t *am = NULL;
            static int n_am = 0;
            am = realloc(am, sizeof(int32_t) * (size_t) (n_am + m));
            for (int t = 0; t < m; t++) am[n_am + t] = qw_argmax(e->logits + (size_t) t * e->m.hp.n_vocab, e->m.hp.n_vocab);
            n_am += m;
            if (i + m == n) {
                char path[1200];
                if (qw_mkdirs(o->dump_dir)) QW_DIE("cannot create %s", o->dump_dir);
                snprintf(path, sizeof path, "%s/argmax.i32", o->dump_dir);
                FILE *f = fopen(path, "wb"); fwrite(am, 4, (size_t) n_am, f); fclose(f);
                free(am); am = NULL; n_am = 0;
                snprintf(path, sizeof path, "%s/logits_last.f32", o->dump_dir);
                f = fopen(path, "wb"); fwrite(e->logits + (size_t) (m - 1) * e->m.hp.n_vocab, 4, (size_t) e->m.hp.n_vocab, f); fclose(f);
                // keep only the last position's logits at the front for generation
                memmove(e->logits, e->logits + (size_t) (m - 1) * e->m.hp.n_vocab, sizeof(float) * (size_t) e->m.hp.n_vocab);
            }
        }
    }
}

// A token can end inside a UTF-8 character (byte-level BPE): hold back an unfinished character until
// the next token completes it, so a console never shows half of one as junk.
static char out_pend[8];
static int n_pend;

static void out_flush(void) {
    if (n_pend) fwrite(out_pend, 1, (size_t) n_pend, stdout);
    n_pend = 0;
    fflush(stdout);
}

static void print_token(engine *e, int32_t t) {
    char buf[520];
    memcpy(buf, out_pend, (size_t) n_pend);
    const int l = n_pend + qw_token_to_bytes(e->tok, t, buf + n_pend, sizeof buf - (size_t) n_pend);
    if (l <= 0) return;
    // the last character's lead byte, and how long that character should be
    int lead = l - 1;
    while (lead > 0 && lead > l - 4 && ((uint8_t) buf[lead] & 0xC0) == 0x80) lead--;
    const uint8_t c = (uint8_t) buf[lead];
    const int want = c >= 0xF0 && c < 0xF8 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    const int keep = lead >= 0 && l - lead < want && c >= 0xC0 && c < 0xF8 ? l - lead : 0;
    fwrite(buf, 1, (size_t) (l - keep), stdout);
    memcpy(out_pend, buf + l - keep, (size_t) keep);
    n_pend = keep;
    fflush(stdout);
}

static int is_stop(engine *e, int32_t t) {
    return t == e->m.hp.eos_token || t == qw_token_id(e->tok, "<|endoftext|>");
}

static int stop_cb(void *ud, int32_t t) { return is_stop(ud, t); }

// one line after every generation: speed, first-token latency, cache, MTP, SSD reads, memory
static void footer(engine *e, int n_gen, double t_gen, double ttft) {
    qw_experts_stats xs = qw_experts_get_stats(e->m.experts);
    qw_dec_stats ds = qw_dec_get_stats(e->dec);
    char hit[32] = "-", mtp[64] = "MTP off";
    if (xs.hits + xs.misses) snprintf(hit, sizeof hit, "%.1f%%", 100.0 * xs.hits / (xs.hits + xs.misses));
    if (ds.rounds)
        snprintf(mtp, sizeof mtp, "MTP accept %.0f%% (%.2f tok/pass)", 100.0 * ds.accepted / QW_MAX(1, ds.drafted),
                 (double) ds.emitted / QW_MAX(1, ds.rounds));
    if (!qw_dec_mtp(e->dec)) snprintf(mtp, sizeof mtp, "MTP off");
    fprintf(stderr, "[%.2f tok/s | TTFT %.2fs | expert hit %s | %s | SSD %.0f MB/tok | peak RSS %.2f GB]\n",
            n_gen / QW_MAX(t_gen, 1e-9), ttft, hit, mtp, xs.bytes_read / 1e6 / QW_MAX(1, n_gen), qw_peak_rss() / 1e9);
}

static int32_t *build_prompt(engine *e, const opts *o, const char *text, int *n_out) {
    char *templ = NULL;
    const char *src = text;
    if (!o->raw) {
        size_t cap = strlen(text) + (o->system ? strlen(o->system) : 0) + 512;
        templ = malloc(cap);
        const char *roles[1] = { "user" };
        const char *msgs[1] = { text };
        if (qw_chat_format(o->system, roles, msgs, 1, o->effort, templ, cap) < 0) QW_DIE("prompt too long");
        src = templ;
    }
    int cap = (int) strlen(src) + 16;
    int32_t *toks = malloc(sizeof(int32_t) * (size_t) cap);
    int n = qw_tokenize(e->tok, src, 1, toks, cap);
    if (n < 0) QW_DIE("tokenization failed");
    free(templ);
    *n_out = n;
    return toks;
}

static void print_stats(engine *e, int n_prompt, double t_prompt, int n_gen, double t_gen) {
    qw_experts_stats xs = qw_experts_get_stats(e->m.experts);
    qw_ngram_stats ns = qw_ngram_get_stats(e->m.ngram);
    fprintf(stderr, "\n[prompt %d tok %.2fs = %.1f tok/s | gen %d tok %.2fs = %.2f tok/s | expert hit %.1f%% read %.2f GB wait %.2fs prefetch used %llu/%llu | ngram %.1f ms/tok | peak RSS %.2f GB]\n",
            n_prompt, t_prompt, n_prompt / QW_MAX(t_prompt, 1e-9), n_gen, t_gen, n_gen / QW_MAX(t_gen, 1e-9),
            100.0 * xs.hits / QW_MAX(1, xs.hits + xs.misses), xs.bytes_read / 1e9, xs.wait_s,
            (unsigned long long) xs.prefetch_used, (unsigned long long) xs.prefetch_issued, 1000.0 * ns.time_s / QW_MAX(1, ns.lookups / 16), qw_peak_rss() / 1e9);
}

static int cmd_run(const opts *o) {
    engine e;
    engine_open(&e, o);
    int32_t *toks;
    int n;
    if (o->tokens_file) {
        size_t len;
        char *raw = read_file(o->tokens_file, &len);
        toks = (int32_t *) raw;
        n = (int) (len / 4);
    } else {
        char *text = o->prompt_file ? read_file(o->prompt_file, NULL) : strdup(o->prompt ? o->prompt : "Hello!");
        toks = build_prompt(&e, o, text, &n);
        free(text);
    }
    if (n + o->n_gen > o->ctx) QW_DIE("prompt (%d tokens) + %d new tokens exceeds the context (%d)", n, o->n_gen, o->ctx);
    if (o->dump_dir) { qw_ctx_set_tap(e.ctx, dump_tap, NULL); qw_ctx_set_route_tap(e.ctx, route_tap, NULL); }

    qw_sampler *smp = qw_sampler_new(o->sp, e.m.hp.n_vocab);
    for (int i = 0; i < n; i++) qw_sampler_accept(smp, toks[i]);
    double t0 = qw_time();
    if (o->dump_dir || o->teacher) prefill(&e, o, toks, n, o->dump_dir != NULL);
    else {
        // Ctrl-C while a long prompt is read stops it (generation below then does not start)
        qw_interrupt_install();
        if (qw_dec_feed(e.dec, toks, n, o->batch) < 0) QW_DIE("forward failed");
    }
    double t_prompt = qw_time() - t0;
    if (o->verbose) {
        fprintf(stderr, "prompt: %d tokens in %.2fs = %.1f tok/s\n", n, t_prompt, n / t_prompt);
        qw_prof_print(stderr, n);
    }
    if (o->dump_dir) { dump_write(o->dump_dir); qw_ctx_set_tap(e.ctx, NULL, NULL); qw_ctx_set_route_tap(e.ctx, NULL, NULL); }

    if (o->teacher) {
        // teacher forcing: feed the reference continuation and check each next-token prediction.
        // A miss counts as a near-tie when the reference token's logit is within 1.0 of the top.
        size_t len;
        int32_t *ref = (int32_t *) read_file(o->teacher, &len);
        const int nr = (int) (len / 4);
        int agree = 0, ties = 0, hard = 0;
        double worst_gap = 0;
        for (int i = 0; i < nr; i++) {
            const int32_t top = qw_argmax(e.logits, e.m.hp.n_vocab);
            if (top == ref[i]) agree++;
            else {
                const double gap = e.logits[top] - e.logits[ref[i]];
                worst_gap = gap > worst_gap ? gap : worst_gap;
                if (gap < 1.0) ties++; else hard++;
                if (o->verbose) fprintf(stderr, "  pos %d: engine %d, reference %d, logit gap %.3f\n", i, top, ref[i], gap);
            }
            if (i + 1 < nr && qw_forward(e.ctx, &ref[i], 1, e.logits, NULL)) QW_DIE("forward failed");
        }
        printf("teacher: %d/%d agree, %d near-ties, %d hard misses, worst gap %.3f\n", agree, nr, ties, hard, worst_gap);
        free(ref);
        engine_close(&e);
        return hard ? 2 : 0;
    }
    int32_t *gen = malloc(sizeof(int32_t) * (size_t) (o->n_gen + 1));
    int ng = 0;
    qw_prof_reset();
    const double cpu0 = qw_cpu_seconds();
    qw_experts_reset_stats(e.m.experts);
    t0 = qw_time();
    double ttft = 0;
    int stopped = 0;
    // Ctrl-C stops the answer; the footer and the warm-start file still get written
    qw_interrupt_install();
    while (ng < o->n_gen && !stopped && !qw_interrupted()) {
        int32_t buf[QW_DEC_MAX_OUT];
        const int k = qw_dec_next(e.dec, smp, buf, QW_MIN(o->n_gen - ng, QW_DEC_MAX_OUT), stop_cb, &e);
        if (k < 0) QW_DIE("forward failed");
        if (!ng) ttft = t_prompt + qw_time() - t0;
        for (int i = 0; i < k; i++) {
            gen[ng++] = buf[i];
            if (is_stop(&e, buf[i])) { stopped = 1; break; }   // counted and saved, not printed (as in chat)
            if (!o->no_stream) print_token(&e, buf[i]);
        }
    }
    double t_gen = qw_time() - t0;
    if (qw_interrupted()) fprintf(stderr, "\n[stopped]");
    out_flush();
    if (!o->no_stream) printf("\n");
    fflush(stdout);
    footer(&e, ng, t_gen, ttft);
    if (o->out_tokens) { FILE *f = fopen(o->out_tokens, "wb"); fwrite(gen, 4, (size_t) ng, f); fclose(f); }
    const double cpu = qw_cpu_seconds() - cpu0;
    if (o->verbose) {
        print_stats(&e, n, t_prompt, ng, t_gen);
        qw_prof_print(stderr, ng);
        const qw_dec_stats ds = qw_dec_get_stats(e.dec);
        if (ds.rounds) fprintf(stderr, "MTP: %llu passes, draft %.1f ms and verify %.1f ms per pass\n", (unsigned long long) ds.rounds,
                               1000 * ds.t_draft / ds.rounds, 1000 * ds.t_verify / ds.rounds);
        fprintf(stderr, "generation CPU time %.1fs over %.1fs wall with %d threads = %.0f%% busy (spin-waiting counts as busy)\n",
                cpu, t_gen, qw_pool_size(), 100 * cpu / (t_gen * qw_pool_size()));
    }
    qw_sampler_free(smp);
    free(gen);
    free(toks);
    engine_close(&e);
    return 0;
}

static int cmd_tokenize(const opts *o) {
    engine e;
    memset(&e, 0, sizeof e);
    char defdir[1024];
    const char *dir = model_dir(o, defdir, sizeof defdir);
    char path[1200];
    snprintf(path, sizeof path, "%s/tokenizer.bin", dir);
    qw_tokenizer *tk = qw_tokenizer_load(path);
    if (!tk) QW_DIE("cannot load %s", path);
    char *text = o->prompt_file ? read_file(o->prompt_file, NULL) : strdup(o->prompt ? o->prompt : "");
    int cap = (int) strlen(text) + 16;
    int32_t *toks = malloc(sizeof(int32_t) * (size_t) cap);
    int n = qw_tokenize(tk, text, 1, toks, cap);
    if (o->out_tokens) { FILE *f = fopen(o->out_tokens, "wb"); fwrite(toks, 4, (size_t) n, f); fclose(f); }
    else { for (int i = 0; i < n; i++) printf("%d ", toks[i]); printf("\n"); }
    free(text); free(toks);
    qw_tokenizer_free(tk);
    return 0;
}

static int cmd_chat(const opts *o) {
    engine e;
    engine_open(&e, o);
    qw_sampler *smp = qw_sampler_new(o->sp, e.m.hp.n_vocab);
    fprintf(stderr, "Qwen4-35B-A3B chat. Type a message and press Enter; Ctrl-C stops an answer, /reset clears the "
                    "conversation, /quit or Ctrl-C at the prompt exits.\n");
    // Ctrl-C: during an answer it stops the answer; at the prompt it ends the chat (and saves the warm start)
    qw_interrupt_install();
    char *line = NULL;
    size_t line_cap = 0;
    // the conversation lives in the context; each turn appends its tokens
    int first = 1;
    int cut = 0;   // the last answer ended early (Ctrl-C or context): its end-of-turn token is missing
    for (;;) {
        fprintf(stderr, "\n> ");
        if (qw_read_line(stdin, &line, &line_cap) < 0) { fprintf(stderr, "\n"); break; }
        if (!strcmp(line, "/quit") || !strcmp(line, "/exit")) break;
        if (!strcmp(line, "/reset")) { qw_ctx_reset(e.ctx); qw_dec_reset(e.dec); first = 1; cut = 0; continue; }
        if (!line[0]) continue;
        // room for the template around the message and the system prompt (the first turn has both)
        const size_t bcap = strlen(line) + (o->system ? strlen(o->system) : 0) + 512;
        char *buf = malloc(bcap);
        int len;
        if (first) {
            const char *roles[1] = { "user" };
            const char *msgs[1] = { line };
            len = qw_chat_format(o->system, roles, msgs, 1, o->effort, buf, bcap);
            first = 0;
        } else {
            len = snprintf(buf, bcap, "%s\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>%s",
                           cut ? "<|im_end|>" : "", line, !strcmp(o->effort, "off") ? "</think>" : "");
        }
        if (len < 0 || (size_t) len >= bcap) QW_DIE("could not format the message (%zu bytes)", strlen(line));
        int cap = (int) strlen(buf) + 16;
        int32_t *toks = malloc(sizeof(int32_t) * (size_t) cap);
        int n = qw_tokenize(e.tok, buf, 1, toks, cap);
        free(buf);
        if (qw_ctx_pos(e.ctx) + n + 64 > o->ctx) { fprintf(stderr, "[context full: /reset]\n"); free(toks); continue; }
        double t0 = qw_time();
        for (int i = 0; i < n; i++) qw_sampler_accept(smp, toks[i]);
        const int frc = qw_dec_feed(e.dec, toks, n, o->batch);
        if (frc < 0) QW_DIE("forward failed");
        double tp = qw_time() - t0;
        free(toks);
        if (frc == QW_DEC_INTERRUPTED) {
            // the part read so far stays in the conversation; the next turn closes it like a cut answer
            fprintf(stderr, "[stopped reading the message: the part read so far stays in the conversation; /reset clears it]\n");
            qw_interrupt_clear();
            cut = 1;
            continue;
        }
        qw_experts_reset_stats(e.m.experts);
        qw_dec_reset_stats(e.dec);
        int ng = 0, stopped = 0;
        double ttft = 0;
        t0 = qw_time();
        // the end-of-turn token stays pending: the next turn's feed puts it in the context first
        while (!stopped && !qw_interrupted() && qw_ctx_pos(e.ctx) + QW_DEC_MAX_OUT + 1 < o->ctx) {
            int32_t buf[QW_DEC_MAX_OUT];
            const int k = qw_dec_next(e.dec, smp, buf, QW_DEC_MAX_OUT, stop_cb, &e);
            if (k < 0) QW_DIE("forward failed");
            if (!ng) ttft = tp + qw_time() - t0;
            for (int i = 0; i < k; i++) {
                ng++;
                if (is_stop(&e, buf[i])) { stopped = 1; break; }
                print_token(&e, buf[i]);
            }
        }
        // an answer cut short has no end-of-turn token: the next turn starts by closing it
        cut = !stopped;
        out_flush();
        if (qw_interrupted()) { fprintf(stderr, "\n[stopped]"); qw_interrupt_clear(); }
        printf("\n");
        fflush(stdout);
        footer(&e, ng, qw_time() - t0, ttft);
    }
    free(line);
    qw_sampler_free(smp);
    engine_close(&e);
    return 0;
}

static int cmd_bench(const opts *o_in) {
    opts o = *o_in;
    engine e;
    engine_open(&e, &o);
    // prompt: bench/prompt.txt (a ~500-token document and a request, chat template applied), at most
    // 512 tokens; generation: 256 greedy tokens. A natural prompt matters: repeated text inflates the
    // expert cache hit rate.
    char *text = o.prompt_file ? read_file(o.prompt_file, NULL) : strdup(qw_bench_prompt);
    int cap = (int) strlen(text) + 16;
    int32_t *toks = malloc(sizeof(int32_t) * (size_t) cap);
    int n = qw_tokenize(e.tok, text, 1, toks, cap);
    const int n_prompt = QW_MIN(512, n);
    const int n_gen = o.n_gen > 0 && o.n_gen < 512 ? o.n_gen : 256;
    qw_experts_reset_stats(e.m.experts);
    qw_experts_stats xs0 = qw_experts_get_stats(e.m.experts);
    double t0 = qw_time();
    if (qw_dec_feed(e.dec, toks, n_prompt, o.batch) < 0) QW_DIE("forward failed");
    double tp = qw_time() - t0;
    xs0 = qw_experts_get_stats(e.m.experts);
    qw_experts_reset_stats(e.m.experts);
    // generation: greedy, never stops early, the same tokens with or without MTP
    qw_sampler_params gp = { 0 };
    gp.repeat_penalty = 1.0f;
    qw_sampler *smp = qw_sampler_new(gp, e.m.hp.n_vocab);
    int32_t *gen = malloc(sizeof(int32_t) * (size_t) n_gen);
    int ng = 0;
    double tf = 0;
    t0 = qw_time();
    while (ng < n_gen) {
        int32_t buf[QW_DEC_MAX_OUT];
        const int k = qw_dec_next(e.dec, smp, buf, QW_MIN(n_gen - ng, QW_DEC_MAX_OUT), NULL, NULL);
        if (k < 0) QW_DIE("forward failed");
        if (!ng) tf = qw_time() - t0;
        for (int i = 0; i < k; i++) gen[ng++] = buf[i];
    }
    double tg = qw_time() - t0;
    qw_experts_stats xs = qw_experts_get_stats(e.m.experts);
    qw_dec_stats ds = qw_dec_get_stats(e.dec);
    if (o.out_tokens) { FILE *f = fopen(o.out_tokens, "wb"); fwrite(gen, 4, (size_t) ng, f); fclose(f); }
    printf("prompt_tokens=%d prompt_tps=%.2f gen_tokens=%d gen_tps=%.2f ttft_s=%.3f peak_rss_gb=%.2f expert_hit=%.3f "
           "ssd_mb_per_tok=%.1f prefetch_useful=%.3f mtp_accept=%.3f tok_per_pass=%.2f prompt_ssd_mb_per_tok=%.1f "
           "wait_ms_per_tok=%.1f prefetch_per_tok=%.2f draft_ms_per_pass=%.1f verify_ms_per_pass=%.1f\n",
           n_prompt, n_prompt / tp, n_gen, n_gen / tg, tp + tf, qw_peak_rss() / 1e9,
           (double) xs.hits / QW_MAX(1, xs.hits + xs.misses), xs.bytes_read / 1e6 / n_gen,
           (double) xs.prefetch_used / QW_MAX(1, xs.prefetch_issued),
           ds.drafted ? (double) ds.accepted / ds.drafted : 0.0, (double) ds.emitted / QW_MAX(1, ds.rounds),
           xs0.bytes_read / 1e6 / n_prompt,
           1000 * xs.wait_s / n_gen, (double) xs.prefetch_issued / n_gen,
           1000 * ds.t_draft / QW_MAX(1, ds.rounds), 1000 * ds.t_verify / QW_MAX(1, ds.rounds));
    footer(&e, ng, tg, tp + tf);
    qw_sampler_free(smp);
    free(gen);
    free(text); free(toks);
    engine_close(&e);
    return 0;
}

// ---------------------------------------------------------------- kld: compare with llama-perplexity --kl-divergence-base
// Same chunking and statistics as llama.cpp's perplexity tool: each chunk of n_ctx tokens starts from an
// empty context; positions n_ctx/2 .. n_ctx-2 are scored against the next token.
typedef struct {
    double sum_nll, sum_nll2, sum_nll_base, sum_kld, sum_kld2;
    size_t n_same_top, count;
} kld_acc;

static float kld_one(int nv, const float *logits, const uint16_t *base, int tok, kld_acc *k) {
    float max_logit = logits[0];
    int imax = 0;
    for (int i = 1; i < nv; i++) if (logits[i] > max_logit) { max_logit = logits[i]; imax = i; }
    double sum_exp = 0;
    for (int i = 0; i < nv; i++) sum_exp += expf(logits[i] - max_logit);
    const float log_sum_exp = (float) log(sum_exp);
    const float scale = ((const float *) base)[0], min_log_prob = ((const float *) base)[1];
    base += 4;
    const float nll = max_logit + log_sum_exp - logits[tok];
    k->sum_nll += nll; k->sum_nll2 += (double) nll * nll;
    k->sum_nll_base += -(scale * base[tok] + min_log_prob);
    max_logit += log_sum_exp;
    double sum = 0;
    int imax_base = -1;
    float pmax = 0;
    for (int i = 0; i < nv; i++) {
        const float pl = scale * base[i] + min_log_prob;
        if (i == 0 || pl > pmax) { pmax = pl; imax_base = i; }
        if (pl > -16.f) sum += expf(pl) * (pl - logits[i] + max_logit);
    }
    k->sum_kld += sum; k->sum_kld2 += sum * sum;
    k->count++;
    k->n_same_top += imax == imax_base;
    return (float) sum;
}

static int cmp_float(const void *a, const void *b) { float x = *(const float *) a, y = *(const float *) b; return x < y ? -1 : x > y; }

static float percentile(const float *v, size_t n, float frac) {
    float p = frac * (float) (n - 1);
    size_t ip = (size_t) p;
    p -= (float) ip;
    return (1 - p) * v[ip] + p * v[QW_MIN(ip + 1, n - 1)];
}

static int cmd_kld(const opts *o_in) {
    opts o = *o_in;
    if (!o.kld_base) QW_DIE("--kld-base FILE required");
    FILE *f = fopen(o.kld_base, "rb");
    if (!f) QW_DIE("cannot open %s", o.kld_base);
    char magic[8];
    uint32_t n_ctx;
    int32_t n_vocab, n_chunk;
    if (fread(magic, 1, 8, f) != 8 || memcmp(magic, "_logits_", 8) || fread(&n_ctx, 4, 1, f) != 1 || fread(&n_vocab, 4, 1, f) != 1 || fread(&n_chunk, 4, 1, f) != 1)
        QW_DIE("%s is not a llama-perplexity KLD base file", o.kld_base);
    int32_t *tokens = malloc(sizeof(int32_t) * (size_t) n_chunk * n_ctx);
    if (fread(tokens, 4, (size_t) n_chunk * n_ctx, f) != (size_t) n_chunk * n_ctx) QW_DIE("short read");
    const int chunks = o.kld_chunks > 0 ? QW_MIN(o.kld_chunks, n_chunk) : n_chunk;
    if ((int) n_ctx > o.ctx) o.ctx = (int) n_ctx;
    engine e;
    engine_open(&e, &o);
    if (n_vocab != e.m.hp.n_vocab) QW_DIE("vocab mismatch: base %d, model %d", n_vocab, e.m.hp.n_vocab);
    const int first = (int) n_ctx / 2, nscore = (int) n_ctx - 1 - first;
    const size_t nvb = (size_t) (2 * ((n_vocab + 1) / 2) + 4);
    uint16_t *base = malloc(sizeof(uint16_t) * nvb * (size_t) nscore);
    float *klds = malloc(sizeof(float) * (size_t) chunks * nscore);
    kld_acc k = { 0 };
    const int B = o.batch;
    uint8_t want[QW_MAX_BATCH];
    double t0 = qw_time();
    for (int c = 0; c < chunks; c++) {
        if (fread(base, sizeof(uint16_t), nvb * (size_t) nscore, f) != nvb * (size_t) nscore) QW_DIE("short read in chunk %d", c);
        qw_ctx_reset(e.ctx);
        const int32_t *tk = tokens + (size_t) c * n_ctx;
        for (int i = 0; i < (int) n_ctx; i += B) {
            const int m = QW_MIN(B, (int) n_ctx - i);
            int32_t batch[QW_MAX_BATCH];
            memcpy(batch, tk + i, sizeof(int32_t) * (size_t) m);
            if (i == 0 && o.bos >= 0) batch[0] = o.bos;
            int n_out = 0;
            for (int t = 0; t < m; t++) { want[t] = i + t >= first; n_out += want[t]; }
            if (qw_forward(e.ctx, batch, m, e.logits, want)) QW_DIE("forward failed");
            int r = 0;
            for (int t = 0; t < m; t++) {
                if (!want[t]) continue;
                const int pos = i + t;
                if (pos < (int) n_ctx - 1) {
                    const int j = pos - first;
                    klds[(size_t) c * nscore + j] = kld_one(n_vocab, e.logits + (size_t) r * n_vocab, base + (size_t) j * nvb, tk[pos + 1], &k);
                }
                r++;
            }
            (void) n_out;
        }
        fprintf(stderr, "\rchunk %d/%d  ppl %.4f  mean kld %.6f  same top %.2f%%  (%.1f tok/s)", c + 1, chunks, exp(k.sum_nll / k.count),
                k.sum_kld / k.count, 100.0 * k.n_same_top / k.count, (c + 1) * n_ctx / (qw_time() - t0));
    }
    fprintf(stderr, "\n");
    const size_t n = k.count;
    qsort(klds, n, sizeof(float), cmp_float);
    printf("kld: positions=%zu ppl=%.6f ppl_base=%.6f mean_kld=%.6f p99_kld=%.6f same_top=%.4f\n", n, exp(k.sum_nll / n), exp(k.sum_nll_base / n),
           k.sum_kld / n, percentile(klds, n, 0.99f), 100.0 * k.n_same_top / n);
    fclose(f);
    free(tokens); free(base); free(klds);
    engine_close(&e);
    return 0;
}

// ---------------------------------------------------------------- doctor: can this machine run the model?
static int cmd_doctor(const opts *o) {
    char defdir[1024], cpu[64];
    const char *dir = model_dir(o, defdir, sizeof defdir);
    int bad = 0;
    qw_cpu_brand(cpu, sizeof cpu);
    const int cores = qw_cpu_physical_count(), perf = qw_cpu_perf_count();
    if (perf < cores) printf("CPU        %s, %d cores (%d performance, %d efficiency) / %d threads\n", cpu, cores, perf, cores - perf, qw_cpu_count());
    else printf("CPU        %s, %d cores / %d threads\n", cpu, cores, qw_cpu_count());
    const int avx2 = qw_cpu_has_avx2();
    printf("  AVX2+FMA+F16C  %s\n", avx2 ? "yes" : "NO  (required: this CPU cannot run the engine)");
    printf("  AVX-VNNI       %s\n", qw_cpu_has_avxvnni() ? "yes" : "no (optional)");
    bad |= !avx2;
    const size_t total = qw_mem_total();
    const size_t avail = qw_mem_available();
    printf("RAM        %.1f GB total, %.1f GB free%s\n", total / 1e9, avail / 1e9, total < (7500ull << 20) ? "  (under 8 GB: not supported)" : "");
    bad |= total < (7500ull << 20);
    const size_t have = model_bytes(dir);
    // free space on the disk the model folder is (or would be) on: its nearest existing parent
    char at[1024];
    snprintf(at, sizeof at, "%s", dir);
    while (!qw_path_exists(at)) {
        char *cut = strrchr(at, '/'), *cut2 = strrchr(at, '\\');
        if (cut2 > cut) cut = cut2;
        if (!cut || cut == at) { snprintf(at, sizeof at, "."); break; }
        *cut = 0;
    }
    const int64_t free_b = qw_disk_free(at);
    if (free_b >= 0) {
        const double free_gb = free_b / 1e9;
        printf("Disk       %.0f GB free at %s%s\n", free_gb, at,
               !have && free_gb < 40 ? "  (the model needs ~36 GB plus room: not enough)" : "");
        bad |= !have && free_gb < 40;
    }
    if (!have) {
        printf("Model      not found at %s (run the installer, or pass -m DIR)\n", dir);
        return bad ? 1 : 0;
    }
    printf("Model      %.1f GB at %s\n", have / 1e9, dir);
    // random 2 MB direct reads from experts.bin: the access pattern of expert cache misses
    char p[1200];
    snprintf(p, sizeof p, "%s/experts.bin", dir);
    qw_file *xf = qw_file_open(p, 1);
    const size_t xs = file_size(dir, "experts.bin");
    double rate = 0;
    if (xf && xs > (64u << 20)) {
        void *buf = qw_alloc(2u << 20);
        uint64_t r = 0x9E3779B97F4A7C15ull, bytes = 0;
        const double t0 = qw_time();
        while (qw_time() - t0 < 3.0) {
            r ^= r << 13; r ^= r >> 7; r ^= r << 17;
            const int64_t off = (int64_t) ((r % ((xs - (2u << 20)) / 4096)) * 4096);
            if (qw_file_read(xf, buf, 2u << 20, off)) break;
            bytes += 2u << 20;
        }
        rate = bytes / (qw_time() - t0);
        qw_free(buf);
        qw_file_close(xf);
        printf("SSD        %.2f GB/s random 2 MB reads (one thread)%s\n", rate / 1e9, rate < 300e6 ? "  (under 300 MB/s: hard disk or slow eMMC, not supported)" : "");
        bad |= rate < 300e6;
    }
    const size_t budget = auto_budget(dir);
    if (!budget) printf("Plan       the whole model fits in free RAM: memory-mapped, fastest mode\n");
    else {
        const double bb = file_size(dir, "backbone.bin") / 1e9;
        const double least = bb + 1.5;   // backbone + buffers (~1 GB at the default context) + a modest expert cache
        if (budget / 1e9 >= least)
            printf("Plan       stream experts from the SSD with a %.1f GB RAM budget (backbone %.1f GB stays in RAM)\n", budget / 1e9, bb);
        else
            printf("Plan       stream experts from the SSD; only %.1f GB of RAM is free, so qwen4 will take about %.1f GB anyway\n"
                   "           (other programs may be moved out of RAM; closing some makes qwen4 faster)\n", qw_mem_available() / 1e9, least);
    }
    printf("Verdict    %s\n", bad ? "this machine does not meet the requirements" : "OK: run  qwen4 chat");
    if (!bad) printf("           measured speeds per machine: bench/results.csv; on yours: qwen4 bench\n");
    printf("Version    qwen4 %s\n", QW_VERSION);
    return bad ? 1 : 0;
}

// qwen4 tune: measure again and show the result
static int cmd_tune(opts *o) {
    char defdir[1024];
    const char *dir = model_dir(o, defdir, sizeof defdir);
    if (model_bytes(dir)) {
        engine e;
        engine_open(&e, o);
        engine_close(&e);
    } else {
        printf("no model at %s: measured the threads only\n", dir);
    }
    printf("threads %d (%.1f GB/s on the test workload)", g_tune.threads, g_tune.thread_gbs);
    if (g_tune_have) printf(", MTP %d drafts, %.2f tok/s", g_tune_now.mtp_max, g_tune_now.tok_s);
    if (g_tune.ngen > 1) printf(" (tune.json holds results for %d model folders/RAM budgets)", g_tune.ngen);
    printf("\nsaved in %s\n", g_tune_path);
    return 0;
}

int main(int argc, char **argv) {
    qw_platform_init();
    if (argc > 1 && (!strcmp(argv[1], "--version") || !strcmp(argv[1], "version"))) { printf("qwen4 %s\n", QW_VERSION); return 0; }
    // doctor reports a missing AVX2 instead of exiting
    if (argc > 1 && !strcmp(argv[1], "doctor")) { opts o; parse(&o, argc, argv); return cmd_doctor(&o); }
    qw_cpu_check_or_die();
    opts o;
    parse(&o, argc, argv);
    qw_cpu_init_kernels(o.scalar);
    if (!strcmp(o.cmd, "tune")) { o.retune = 1; o.no_tune = 0; o.threads = 0; o.mtp_set = o.prefetch_set = 0; o.mtp_max = 3; }
    // the tuner serves the user-facing commands, not the developer modes, which must stay reproducible
    const int user_cmd = !strcmp(o.cmd, "run") || !strcmp(o.cmd, "chat") || !strcmp(o.cmd, "bench") || !strcmp(o.cmd, "tune");
    const char *nt = getenv("QWEN4_NO_TUNE");
    if (user_cmd && !o.no_tune && !(nt && *nt && strcmp(nt, "0")) && !o.tokens_file && !o.dump_dir && !o.teacher && !o.scalar)
        tune_prepare(&o);
    if (!strcmp(o.cmd, "tune")) return cmd_tune(&o);
    if (!strcmp(o.cmd, "run")) return cmd_run(&o);
    if (!strcmp(o.cmd, "chat")) return cmd_chat(&o);
    if (!strcmp(o.cmd, "bench")) return cmd_bench(&o);
    if (!strcmp(o.cmd, "tokenize")) return cmd_tokenize(&o);
    if (!strcmp(o.cmd, "kld")) return cmd_kld(&o);
    if (!strcmp(o.cmd, "doctor")) return cmd_doctor(&o);
    usage();
    return 1;
}
