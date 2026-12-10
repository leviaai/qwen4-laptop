// Self-tuner: measures this machine once and keeps the result in tune.json in the cache folder
// (~/.cache/qwen4 on Linux, %LOCALAPPDATA%\qwen4\cache on Windows). `qwen4 tune` measures again.
//
// - math threads: a memory-bound quantized matrix-vector workload, like generation, timed at several
//   thread counts (on a hybrid CPU including "performance cores only"); measured without the model
// - MTP draft length and prefetch: short greedy generations on the real model at each setting, in the
//   RAM budget the engine runs with (main.c); they depend on the disk, so they are kept per model folder
//   and budget, up to QW_TUNE_MAX_GEN of them (switching between budgets does not measure each time)
// Options given on the command line always win over tune.json.
#ifndef QW_TUNER_H
#define QW_TUNER_H

#include <stddef.h>

// MTP and prefetch as measured with one model folder at one RAM budget
typedef struct {
    char model[1024];    // model folder
    size_t budget;       // RAM budget (0: whole model in RAM)
    int mtp_max;         // MTP draft length picked
    int prefetch;        // 1: prefetch on
    double tok_s;        // generation speed with these settings on the tuning prompts
} qw_tune_gen;

#define QW_TUNE_MAX_GEN 8   // results kept; when all are in use, the oldest goes

typedef struct {
    char cpu[64];        // the CPU the file was made on: another CPU (or a moved disk) measures again
    int threads;         // 0: not measured
    double thread_gbs;   // the workload's speed at that count, GB/s of weights (for the record)
    int ngen;
    qw_tune_gen gen[QW_TUNE_MAX_GEN];   // oldest first
} qw_tune;

void qw_tune_init(qw_tune *t);
int  qw_tune_path(char *buf, size_t n);            // <cache folder>/tune.json; 0 if there is none
int  qw_tune_load(qw_tune *t, const char *path);   // 0 on success; reads version 1 files (one result) too
int  qw_tune_save(const qw_tune *t, const char *path);

// RAM budgets count as the same within 20% (the automatic one follows the free RAM of the moment)
int qw_tune_budget_close(size_t a, size_t b);
// The result for this model folder at the closest of the close budgets; NULL if there is none
const qw_tune_gen *qw_tune_find(const qw_tune *t, const char *model, size_t budget);
// Keep a new result: it replaces the one for the same folder at a close budget, or is added at the end
// (dropping the oldest when all QW_TUNE_MAX_GEN are in use)
void qw_tune_put(qw_tune *t, const qw_tune_gen *g);

// The thread count that runs the workload fastest; within 3% of the best, the fewest threads (less heat,
// and room for the I/O threads). Takes a few seconds; prints each count's speed when verbose.
int qw_tune_threads(int verbose, double *gbs);

#endif
