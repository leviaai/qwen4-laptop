// Self-tuner: measures this machine once and keeps the result in tune.json in the cache folder
// (~/.cache/qwen4 on Linux, %LOCALAPPDATA%\qwen4\cache on Windows). `qwen4 tune` measures again.
//
// - math threads: a memory-bound quantized matrix-vector workload, like generation, timed at several
//   thread counts (on a hybrid CPU including "performance cores only"); measured without the model
// - MTP draft length and prefetch: short greedy generations on the real model at each setting, in the
//   RAM budget the engine runs with (main.c); they depend on the disk, so they are kept per model folder
//   and budget
// Options given on the command line always win over tune.json.
#ifndef QW_TUNER_H
#define QW_TUNER_H

#include <stddef.h>

typedef struct {
    char cpu[64];        // the CPU the file was made on: another CPU (or a moved disk) measures again
    int threads;         // 0: not measured
    double thread_gbs;   // the workload's speed at that count, GB/s of weights (for the record)
    char model[1024];    // model folder the settings below were measured with ("": not measured)
    size_t budget;       // ... at this RAM budget (0: whole model in RAM)
    int mtp_max;         // -1: not measured
    int prefetch;        // -1: not measured
    double tok_s;        // generation speed with these settings on the tuning prompts
} qw_tune;

void qw_tune_init(qw_tune *t);
int  qw_tune_path(char *buf, size_t n);            // <cache folder>/tune.json; 0 if there is none
int  qw_tune_load(qw_tune *t, const char *path);   // 0 on success
int  qw_tune_save(const qw_tune *t, const char *path);

// The thread count that runs the workload fastest; within 3% of the best, the fewest threads (less heat,
// and room for the I/O threads). Takes a few seconds; prints each count's speed when verbose.
int qw_tune_threads(int verbose, double *gbs);

#endif
