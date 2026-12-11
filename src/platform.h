// OS interface. platform_linux.c and platform_win.c implement it; nothing else includes OS headers.
#ifndef QW_PLATFORM_H
#define QW_PLATFORM_H

#include "common.h"

// Paths are UTF-8 on every OS. Call once at the start of main: on Windows it sets the console to UTF-8,
// LF-only output and keeps the process off power-throttled (efficiency-only) scheduling.
void qw_platform_init(void);

// ---- memory
void   qw_set_ram_budget(size_t bytes);   // 0 = unlimited; qw_alloc dies past it
size_t qw_ram_budget(void);
size_t qw_mem_available(void);            // RAM the process can still get (on Windows also limited by the commit limit)
size_t qw_mem_total(void);                // installed RAM the OS reports
size_t qw_peak_rss(void);
double qw_cpu_seconds(void);              // CPU time used by this process (user + system)

// ---- folders
#ifdef _WIN32
#define QW_PATH_SEP "\\"
#else
#define QW_PATH_SEP "/"
#endif
int     qw_app_dir(char *buf, size_t n);      // ~/.qwen4, or %LOCALAPPDATA%\qwen4; 0 if unknown
int     qw_cache_dir(char *buf, size_t n);    // ~/.cache/qwen4, or %LOCALAPPDATA%\qwen4\cache; 0 if unknown
int     qw_mkdirs(const char *path);          // like mkdir -p; 0 on success
int64_t qw_path_size(const char *path);       // size of a file, -1 if missing
int64_t qw_disk_free(const char *path);       // bytes free for this user on the disk holding path, -1 if unknown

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
// give back the RAM of the whole pages inside [p, p + len) of a qw_load_anon block (never read them again);
// returns the bytes given back
size_t   qw_anon_discard(const void *p, size_t len);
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
void qw_mutex_free(qw_mutex *m);   // NULL is fine; no thread may hold or wait on it
typedef struct qw_cond qw_cond;
qw_cond *qw_cond_new(void);
void qw_cond_wait(qw_cond *c, qw_mutex *m);
void qw_cond_broadcast(qw_cond *c);
void qw_cond_free(qw_cond *c);     // NULL is fine; no thread may wait on it

int qw_cpu_count(void);            // logical CPUs in the affinity mask
int qw_cpu_physical_count(void);   // physical cores in the affinity mask (default thread count)
int qw_cpu_perf_count(void);       // of those, performance cores on a hybrid CPU (all of them otherwise)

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
// On Windows a console stdin is read as UTF-16 and converted, so typed non-English text arrives as UTF-8.
long qw_read_line(FILE *f, char **buf, size_t *cap);

#endif
