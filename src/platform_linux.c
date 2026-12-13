// Linux implementation of platform.h: pthreads, O_DIRECT + pread, mmap, /proc/meminfo.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>
#include <immintrin.h>

#include "platform.h"

// ---------------------------------------------------------------- memory

static atomic_size_t g_allocated;
static size_t g_budget;

void qw_set_ram_budget(size_t b) { g_budget = b; }
size_t qw_ram_budget(void) { return g_budget; }
size_t qw_allocated_bytes(void) { return atomic_load(&g_allocated); }

#define QW_ALLOC_ALIGN 4096

void *qw_alloc(size_t n) {
    size_t now = atomic_fetch_add(&g_allocated, n) + n;
    if (g_budget && now > g_budget)
        QW_DIE("RAM budget exceeded: need %.2f GB, budget %.2f GB", now / 1e9, g_budget / 1e9);
    void *p = NULL;
    // 4 KB aligned so any buffer can take O_DIRECT reads; the header page keeps the size for qw_free
    if (posix_memalign(&p, QW_ALLOC_ALIGN, n + QW_ALLOC_ALIGN)) QW_DIE("out of memory allocating %zu bytes", n);
    // big buffers (the expert cache) get huge pages before they are touched
    if (n >= (64u << 20)) madvise((void *) (((uintptr_t) p + (2u << 20) - 1) & ~(uintptr_t) ((2u << 20) - 1)), n - (2u << 20), MADV_HUGEPAGE);
    memset(p, 0, n + QW_ALLOC_ALIGN);
    *(size_t *) p = n;
    return (char *) p + QW_ALLOC_ALIGN;
}

void qw_free(void *p) {
    if (!p) return;
    char *base = (char *) p - QW_ALLOC_ALIGN;
    atomic_fetch_sub(&g_allocated, *(size_t *) base);
    free(base);
}

size_t qw_mem_available(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemAvailable: %zu kB", &kb) == 1) break;
    fclose(f);
    size_t avail = kb * 1024;
    // a container's cgroup limit can be lower than what the host reports
    f = fopen("/sys/fs/cgroup/memory.max", "r");
    if (f) {
        size_t lim;
        if (fscanf(f, "%zu", &lim) == 1 && lim < avail) avail = lim;
        fclose(f);
    }
    return avail;
}

size_t qw_mem_total(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    size_t kb = 0;
    while (fgets(line, sizeof line, f))
        if (sscanf(line, "MemTotal: %zu kB", &kb) == 1) break;
    fclose(f);
    return kb * 1024;
}

size_t qw_peak_rss(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (size_t) ru.ru_maxrss * 1024;
}

double qw_cpu_seconds(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return (double) (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) + 1e-6 * (double) (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

void qw_platform_init(void) {}

// ---------------------------------------------------------------- folders

static int home_sub(char *buf, size_t n, const char *sub) {
    const char *h = getenv("HOME");
    if (!h || !*h) return 0;
    return snprintf(buf, n, "%s/%s", h, sub) < (int) n;
}
int qw_app_dir(char *buf, size_t n) { return home_sub(buf, n, ".qwen4"); }
int qw_cache_dir(char *buf, size_t n) { return home_sub(buf, n, ".cache/qwen4"); }

int qw_mkdirs(const char *path) {
    char p[4096];
    if (snprintf(p, sizeof p, "%s", path) >= (int) sizeof p) return -1;
    for (char *s = p + 1; *s; s++)
        if (*s == '/') { *s = 0; if (mkdir(p, 0755) && errno != EEXIST) return -1; *s = '/'; }
    return mkdir(p, 0755) && errno != EEXIST ? -1 : 0;
}

int64_t qw_path_size(const char *path) {
    struct stat st;
    return stat(path, &st) ? -1 : (int64_t) st.st_size;
}

int64_t qw_disk_free(const char *path) {
    struct statvfs vf;
    return statvfs(path, &vf) ? -1 : (int64_t) vf.f_bavail * (int64_t) vf.f_frsize;
}

double qw_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

void qw_sleep_until(double t) {
    if (t <= qw_time()) return;
    struct timespec ts;
    ts.tv_sec = (time_t) t;
    ts.tv_nsec = (long) ((t - (double) ts.tv_sec) * 1e9);
    if (ts.tv_nsec > 999999999L) ts.tv_nsec = 999999999L;
    // same clock as qw_time; returns the error number itself, EINTR when a signal arrives
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL) == EINTR) {}
}

// ---------------------------------------------------------------- Ctrl-C

static volatile sig_atomic_t g_interrupted;

static void on_sigint(int sig) {
    if (g_interrupted) { signal(sig, SIG_DFL); raise(sig); return; }   // second Ctrl-C: the default action
    g_interrupted = 1;
}

void qw_interrupt_install(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;   // no SA_RESTART: a read of the terminal fails with EINTR instead of waiting on
    sigaction(SIGINT, &sa, NULL);
}

int  qw_interrupted(void) { return g_interrupted != 0; }
void qw_interrupt_clear(void) { g_interrupted = 0; }

long qw_read_line(FILE *f, char **buf, size_t *cap) {
    size_t n = 0;
    for (;;) {
        if (*cap - n < 2) {
            *cap = *cap ? *cap * 2 : 4096;
            *buf = realloc(*buf, *cap);
            if (!*buf) QW_DIE("out of memory reading input");
        }
        const size_t room = QW_MIN(*cap - n, (size_t) 1 << 30);
        if (!fgets(*buf + n, (int) room, f)) {
            if (!n || g_interrupted) return -1;   // end of input, or Ctrl-C (read failed with EINTR)
            break;                                 // a last line without a line break
        }
        n += strlen(*buf + n);   // a NUL byte in the input ends the text there
        if (n && (*buf)[n - 1] == '\n') { (*buf)[--n] = 0; break; }
    }
    if (n && (*buf)[n - 1] == '\r') (*buf)[--n] = 0;
    return (long) n;
}

// new threads inherit the signal mask: create them with SIGINT blocked so it reaches the main thread
static void block_sigint(sigset_t *old) {
    sigset_t s;
    sigemptyset(&s);
    sigaddset(&s, SIGINT);
    pthread_sigmask(SIG_BLOCK, &s, old);
}
static void restore_sigmask(const sigset_t *old) { pthread_sigmask(SIG_SETMASK, old, NULL); }

// ---------------------------------------------------------------- files

struct qw_file { int fd; int direct; };

qw_file *qw_file_open(const char *path, int direct) {
    int fd = open(path, O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd < 0 && direct) {   // some filesystems (tmpfs, overlay on old kernels) refuse O_DIRECT
        fd = open(path, O_RDONLY);
        direct = 0;
    }
    if (fd < 0) return NULL;
    qw_file *f = malloc(sizeof *f);
    f->fd = fd;
    f->direct = direct;
    return f;
}

void qw_file_close(qw_file *f) { if (f) { close(f->fd); free(f); } }

int64_t qw_file_size(qw_file *f) {
    struct stat st;
    return fstat(f->fd, &st) ? -1 : (int64_t) st.st_size;
}

int qw_file_read(qw_file *f, void *buf, size_t size, int64_t off) {
    char *p = buf;
    while (size) {
        ssize_t r = pread(f->fd, p, size, off);
        if (r < 0) { if (errno == EINTR) continue; return -1; }
        if (r == 0) return -1;
        p += r; size -= (size_t) r; off += r;
    }
    return 0;
}

const void *qw_mmap(const char *path, size_t *size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    fstat(fd, &st);
    void *p = mmap(NULL, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *size = (size_t) st.st_size;
    return p;
}

void qw_munmap(const void *p, size_t size) { munmap((void *) p, size); }

// Read a whole file into anonymous memory backed by transparent huge pages where the kernel allows.
// Unlike a file mapping, the pages cannot be dropped and faulted back in from disk under memory
// pressure, and 2 MB pages cut TLB misses when the weights are streamed for every token.
#define HUGE_2M (2u << 20)
const void *qw_load_anon(const char *path, size_t *size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    fstat(fd, &st);
    const size_t n = (size_t) st.st_size, cap = (n + HUGE_2M - 1) / HUGE_2M * HUGE_2M;
    // over-allocate by 2 MB to place the data on a 2 MB boundary
    char *raw = mmap(NULL, cap + HUGE_2M, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) { close(fd); return NULL; }
    char *p = (char *) (((uintptr_t) raw + HUGE_2M - 1) & ~(uintptr_t) (HUGE_2M - 1));
    if (p > raw) munmap(raw, (size_t) (p - raw));
    const size_t tail = (size_t) (raw + cap + HUGE_2M - (p + cap));
    if (tail) munmap(p + cap, tail);
    madvise(p, cap, MADV_HUGEPAGE);
    for (size_t off = 0; off < n;) {
        const ssize_t r = pread(fd, p + off, QW_MIN(n - off, (size_t) 64 << 20), (off_t) off);
        if (r <= 0) { close(fd); munmap(p, cap); return NULL; }
        off += (size_t) r;
    }
    close(fd);
    mprotect(p, cap, PROT_READ);
    *size = n;
    return p;
}

void qw_unload_anon(const void *p, size_t size) {
    munmap((void *) p, (size + HUGE_2M - 1) / HUGE_2M * HUGE_2M);
}

size_t qw_anon_discard(const void *p, size_t len) {
    const uintptr_t a = ((uintptr_t) p + 4095) & ~(uintptr_t) 4095, b = ((uintptr_t) p + len) & ~(uintptr_t) 4095;
    if (b <= a) return 0;
    if (madvise((void *) a, b - a, MADV_DONTNEED)) return 0;
    return b - a;
}

int qw_path_exists(const char *path) { struct stat st; return stat(path, &st) == 0; }

int qw_cpu_count(void) {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set) == 0) return CPU_COUNT(&set);
    return (int) sysconf(_SC_NPROCESSORS_ONLN);
}

// a CPU list as the kernel writes it ("0-3,8,10-11") into a set; 0 if the file is missing
static int read_cpu_list(const char *path, cpu_set_t *set) {
    char buf[1024];
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    const int ok = fgets(buf, sizeof buf, f) != NULL;
    fclose(f);
    if (!ok) return 0;
    CPU_ZERO(set);
    char *p = buf;
    while (*p >= '0' && *p <= '9') {
        int a = (int) strtol(p, &p, 10), b = a;
        if (*p == '-') b = (int) strtol(p + 1, &p, 10);
        for (int k = a; k <= b && k < CPU_SETSIZE; k++) CPU_SET(k, set);
        if (*p == ',') p++; else break;
    }
    return 1;
}

// physical cores among the CPUs in set: SMT siblings share execution units and memory bandwidth,
// and the spin-waiting worker pool slows down badly when two workers share a core
static int count_cores(const cpu_set_t *set) {
    cpu_set_t seen, sib;
    CPU_ZERO(&seen);
    int n = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE; cpu++) {
        if (!CPU_ISSET(cpu, set) || CPU_ISSET(cpu, &seen)) continue;
        n++;
        char path[128];
        snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        if (read_cpu_list(path, &sib)) CPU_OR(&seen, &seen, &sib);
    }
    return n;
}

int qw_cpu_physical_count(void) {
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof set, &set)) return qw_cpu_count();
    const int n = count_cores(&set);
    return n > 0 ? n : qw_cpu_count();
}

// Intel hybrid CPUs list their performance cores in /sys/devices/cpu_core/cpus
int qw_cpu_perf_count(void) {
    cpu_set_t set, perf;
    if (sched_getaffinity(0, sizeof set, &set) || !read_cpu_list("/sys/devices/cpu_core/cpus", &perf))
        return qw_cpu_physical_count();
    CPU_AND(&perf, &perf, &set);
    const int n = count_cores(&perf);
    return n > 0 ? n : qw_cpu_physical_count();
}

// ---------------------------------------------------------------- threads

struct qw_thread { pthread_t t; };
struct qw_mutex { pthread_mutex_t m; };
struct qw_cond { pthread_cond_t c; };

typedef struct { void (*fn)(void *); void *arg; } thread_start;
static void *thread_tramp(void *p) { thread_start s = *(thread_start *) p; free(p); s.fn(s.arg); return NULL; }

qw_thread *qw_thread_start(void (*fn)(void *), void *arg) {
    qw_thread *t = malloc(sizeof *t);
    thread_start *s = malloc(sizeof *s);
    s->fn = fn; s->arg = arg;
    sigset_t old;
    block_sigint(&old);
    const int rc = pthread_create(&t->t, NULL, thread_tramp, s);
    restore_sigmask(&old);
    if (rc) QW_DIE("pthread_create failed");
    return t;
}
void qw_thread_join(qw_thread *t) { pthread_join(t->t, NULL); free(t); }
qw_mutex *qw_mutex_new(void) { qw_mutex *m = malloc(sizeof *m); pthread_mutex_init(&m->m, NULL); return m; }
void qw_mutex_lock(qw_mutex *m) { pthread_mutex_lock(&m->m); }
void qw_mutex_unlock(qw_mutex *m) { pthread_mutex_unlock(&m->m); }
qw_cond *qw_cond_new(void) { qw_cond *c = malloc(sizeof *c); pthread_cond_init(&c->c, NULL); return c; }
void qw_cond_wait(qw_cond *c, qw_mutex *m) { pthread_cond_wait(&c->c, &m->m); }
void qw_cond_broadcast(qw_cond *c) { pthread_cond_broadcast(&c->c); }
void qw_mutex_free(qw_mutex *m) { if (m) { pthread_mutex_destroy(&m->m); free(m); } }
void qw_cond_free(qw_cond *c) { if (c) { pthread_cond_destroy(&c->c); free(c); } }

// Worker pool. Workers spin briefly on the job generation, then sleep on a condition variable.
static struct {
    int n;
    pthread_t *threads;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int gen0;                // the generation when the workers started: they wait for the next one
    int stop;
    // each counter on its own cache line: a task grab (next) or a finish (done) does not invalidate the
    // line the waiting workers poll (gen); fn, ctx and n_tasks are read together with gen
    _Alignas(64) atomic_int gen;   // incremented per job
    qw_task_fn fn;
    void *ctx;
    int n_tasks;
    _Alignas(64) atomic_int next;  // next task index
    _Alignas(64) atomic_int done;  // workers finished with the current job
    _Alignas(64) atomic_int sleeping;
} P;

static void pool_work(int thread) {
    for (;;) {
        int t = atomic_fetch_add(&P.next, 1);
        if (t >= P.n_tasks) break;
        P.fn(P.ctx, t, thread);
    }
}

static void *pool_main(void *arg) {
    const int id = (int) (intptr_t) arg;
    int seen = P.gen0;
    for (;;) {
        int spins = 0;
        while (atomic_load_explicit(&P.gen, memory_order_acquire) == seen) {
            if (++spins < 20000) { _mm_pause(); continue; }
            pthread_mutex_lock(&P.mu);
            atomic_fetch_add(&P.sleeping, 1);
            while (atomic_load(&P.gen) == seen && !P.stop) pthread_cond_wait(&P.cv, &P.mu);
            atomic_fetch_sub(&P.sleeping, 1);
            pthread_mutex_unlock(&P.mu);
            spins = 0;
        }
        if (P.stop) return NULL;
        seen = atomic_load(&P.gen);
        pool_work(id);
        atomic_fetch_add_explicit(&P.done, 1, memory_order_release);
    }
}

void qw_pool_init(int n) {
    if (n < 1) n = 1;
    P.n = n;
    P.stop = 0;   // a pool can be started again after qw_pool_shutdown (the tuner does)
    P.gen0 = atomic_load(&P.gen);
    pthread_mutex_init(&P.mu, NULL);
    pthread_cond_init(&P.cv, NULL);
    P.threads = calloc((size_t) n, sizeof(pthread_t));
    sigset_t old;
    block_sigint(&old);
    for (int i = 1; i < n; i++) pthread_create(&P.threads[i], NULL, pool_main, (void *) (intptr_t) i);
    restore_sigmask(&old);
}

int qw_pool_size(void) { return P.n ? P.n : 1; }

void qw_pool_run(qw_task_fn fn, void *ctx, int n_tasks) {
    if (P.n <= 1 || n_tasks <= 1) {
        for (int t = 0; t < n_tasks; t++) fn(ctx, t, 0);
        return;
    }
    P.fn = fn; P.ctx = ctx; P.n_tasks = n_tasks;
    atomic_store(&P.next, 0);
    atomic_store(&P.done, 0);
    atomic_fetch_add_explicit(&P.gen, 1, memory_order_release);
    if (atomic_load(&P.sleeping)) {
        pthread_mutex_lock(&P.mu);
        pthread_cond_broadcast(&P.cv);
        pthread_mutex_unlock(&P.mu);
    }
    pool_work(0);
    while (atomic_load_explicit(&P.done, memory_order_acquire) < P.n - 1) _mm_pause();
}

void qw_pool_shutdown(void) {
    if (P.n <= 1) return;
    pthread_mutex_lock(&P.mu);
    P.stop = 1;
    atomic_fetch_add(&P.gen, 1);
    pthread_cond_broadcast(&P.cv);
    pthread_mutex_unlock(&P.mu);
    for (int i = 1; i < P.n; i++) pthread_join(P.threads[i], NULL);
    free(P.threads);
    P.n = 0;
}
