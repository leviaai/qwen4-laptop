// OS interface. platform_linux.c and platform_win.c implement it; nothing else includes OS headers.
#ifndef QW_PLATFORM_H
#define QW_PLATFORM_H

#include "common.h"

// ---- memory
void   qw_set_ram_budget(size_t bytes);   // 0 = unlimited; qw_alloc dies past it
size_t qw_ram_budget(void);
size_t qw_mem_available(void);            // free RAM the OS reports
size_t qw_peak_rss(void);

// ---- files
typedef struct qw_file qw_file;
qw_file *qw_file_open(const char *path, int direct);   // direct = bypass the page cache (O_DIRECT)
void     qw_file_close(qw_file *f);
int64_t  qw_file_size(qw_file *f);
// read size bytes at offset; for direct files buf, size and offset must be 4 KB aligned. returns 0 on success
int      qw_file_read(qw_file *f, void *buf, size_t size, int64_t offset);
const void *qw_mmap(const char *path, size_t *size);   // read-only mapping of a whole file
void     qw_munmap(const void *p, size_t size);
// read a whole file into anonymous (huge-page) memory: resident, never paged back to the file
const void *qw_load_anon(const char *path, size_t *size);
void     qw_unload_anon(const void *p, size_t size);
int      qw_path_exists(const char *path);

// ---- threads
// run fn(ctx, task, thread) for task in [0, n_tasks) on the pool; the caller's thread takes part.
typedef void (*qw_task_fn)(void *ctx, int task, int thread);
void qw_pool_init(int n_threads);         // total threads including the caller
int  qw_pool_size(void);
void qw_pool_run(qw_task_fn fn, void *ctx, int n_tasks);
void qw_pool_shutdown(void);

typedef struct qw_thread qw_thread;
qw_thread *qw_thread_start(void (*fn)(void *), void *arg);
void       qw_thread_join(qw_thread *t);

typedef struct qw_mutex qw_mutex;
qw_mutex *qw_mutex_new(void);
void qw_mutex_lock(qw_mutex *m);
void qw_mutex_unlock(qw_mutex *m);
typedef struct qw_cond qw_cond;
qw_cond *qw_cond_new(void);
void qw_cond_wait(qw_cond *c, qw_mutex *m);
void qw_cond_broadcast(qw_cond *c);

int qw_cpu_count(void);            // logical CPUs in the affinity mask
int qw_cpu_physical_count(void);   // physical cores in the affinity mask (default thread count)

// ---- time
void qw_sleep_until(double t);     // sleep (not spin) until qw_time() >= t

// ---- Ctrl-C
// After qw_interrupt_install, the first Ctrl-C only sets a flag that loops check (qw_interrupted) to stop
// early and exit cleanly; a blocking read of the terminal returns at once. A second Ctrl-C before
// qw_interrupt_clear ends the process as usual. Threads started here never take the signal.
void qw_interrupt_install(void);
int  qw_interrupted(void);
void qw_interrupt_clear(void);

// One line of any length from f into *buf (grown as needed; *buf = NULL, *cap = 0 to start), without the
// line break. Returns its length, or -1 at the end of input or when Ctrl-C interrupted the read.
long qw_read_line(FILE *f, char **buf, size_t *cap);

#endif
