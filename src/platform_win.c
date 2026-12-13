// Windows implementation of platform.h: Win32 threads, unbuffered overlapped reads, file mappings,
// GlobalMemoryStatusEx. Paths arrive as UTF-8 and are converted to UTF-16 for every Win32 call.
#define WIN32_LEAN_AND_MEAN
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0A00
#endif
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <process.h>
#include <psapi.h>
#include <stdatomic.h>
#include <immintrin.h>

#include "platform.h"

#ifndef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

// UTF-8 -> newly allocated UTF-16, NULL on failure
static wchar_t *widen(const char *s) {
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, NULL, 0);
    if (n <= 0) return NULL;
    wchar_t *w = malloc(sizeof(wchar_t) * (size_t) n);
    if (w) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, -1, w, n);
    return w;
}

void qw_platform_init(void) {
    // UTF-8 console, and LF-only output so scripts that read stdout see the same bytes as on Linux
    // (the console itself starts a new line on LF)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stderr), _O_BINARY);
    // without this Windows may treat a background or battery-powered run as low priority and keep its
    // threads on the efficiency cores at low clocks (EcoQoS)
    PROCESS_POWER_THROTTLING_STATE s;
    memset(&s, 0, sizeof s);
    s.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    s.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    s.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &s, sizeof s);
}

// ---------------------------------------------------------------- memory

static atomic_size_t g_allocated;
static size_t g_budget;

void qw_set_ram_budget(size_t b) { g_budget = b; }
size_t qw_ram_budget(void) { return g_budget; }
size_t qw_allocated_bytes(void) { return atomic_load(&g_allocated); }

#define QW_ALLOC_ALIGN 4096

// VirtualAlloc: page aligned (unbuffered reads need sector-aligned buffers) and already zeroed. Windows
// charges every committed byte to RAM + page file at once, so a buffer too big for the commit limit
// fails here, at startup, rather than later.
void *qw_alloc(size_t n) {
    size_t now = atomic_fetch_add(&g_allocated, n) + n;
    if (g_budget && now > g_budget)
        QW_DIE("RAM budget exceeded: need %.2f GB, budget %.2f GB", now / 1e9, g_budget / 1e9);
    char *p = VirtualAlloc(NULL, n + QW_ALLOC_ALIGN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p)
        QW_DIE("out of memory allocating %.2f GB (Windows needs free RAM or page-file space for all of it; "
               "try a smaller --ram-budget)", n / 1e9);
    *(size_t *) p = n;
    return p + QW_ALLOC_ALIGN;
}

void qw_free(void *p) {
    if (!p) return;
    char *base = (char *) p - QW_ALLOC_ALIGN;
    atomic_fetch_sub(&g_allocated, *(size_t *) base);
    VirtualFree(base, 0, MEM_RELEASE);
}

size_t qw_mem_available(void) {
    MEMORYSTATUSEX s;
    s.dwLength = sizeof s;
    if (!GlobalMemoryStatusEx(&s)) return 0;
    // ullAvailPageFile is what this process can still commit: on a machine with a small page file it can
    // be less than the free RAM, and an allocation past it fails
    return (size_t) QW_MIN(s.ullAvailPhys, s.ullAvailPageFile);
}

size_t qw_mem_total(void) {
    MEMORYSTATUSEX s;
    s.dwLength = sizeof s;
    return GlobalMemoryStatusEx(&s) ? (size_t) s.ullTotalPhys : 0;
}

size_t qw_peak_rss(void) {
    PROCESS_MEMORY_COUNTERS pmc;
    return GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc) ? (size_t) pmc.PeakWorkingSetSize : 0;
}

static double filetime_s(FILETIME f) { return (double) (((uint64_t) f.dwHighDateTime << 32) | f.dwLowDateTime) * 1e-7; }

double qw_cpu_seconds(void) {
    FILETIME c, e, k, u;
    return GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u) ? filetime_s(k) + filetime_s(u) : 0;
}

double qw_time(void) {
    LARGE_INTEGER c, f;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return (double) c.QuadPart / (double) f.QuadPart;
}

void qw_sleep_until(double t) {
    double now;
    while ((now = qw_time()) < t) {
        // a high-resolution timer wakes within ~0.5 ms; Sleep() rounds up to the 15.6 ms system tick
        HANDLE h = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        if (!h) h = CreateWaitableTimerExW(NULL, NULL, 0, TIMER_ALL_ACCESS);
        if (!h) { Sleep((DWORD) ((t - now) * 1000) + 1); continue; }
        LARGE_INTEGER due;
        due.QuadPart = -(LONGLONG) ((t - now) * 1e7);   // negative: relative, in 100 ns units
        if (due.QuadPart >= 0) due.QuadPart = -1;
        if (SetWaitableTimer(h, &due, 0, NULL, NULL, FALSE)) WaitForSingleObject(h, INFINITE);
        else Sleep(1);
        CloseHandle(h);
    }
}

// ---------------------------------------------------------------- folders

static int env_dir(char *buf, size_t n, const char *sub) {
    const char *q = getenv("QWEN4_HOME");
    const char *base = getenv("LOCALAPPDATA");
    int r;
    if (q && *q) r = snprintf(buf, n, "%s%s%s", q, *sub ? "\\" : "", sub);
    else if (base && *base) r = snprintf(buf, n, "%s\\qwen4%s%s", base, *sub ? "\\" : "", sub);
    else return 0;
    return r > 0 && r < (int) n;
}
int qw_app_dir(char *buf, size_t n) { return env_dir(buf, n, ""); }
int qw_cache_dir(char *buf, size_t n) { return env_dir(buf, n, "cache"); }

int qw_mkdirs(const char *path) {
    wchar_t *w = widen(path);
    if (!w) return -1;
    int rc = 0;
    // create each prefix that ends before a separator, then the whole path
    for (wchar_t *s = w; ; s++) {
        const wchar_t c = *s;
        if (c == L'/' || c == L'\\' || c == 0) {
            if (s > w && s[-1] != L':' && !(s - w <= 2 && (w[0] == L'\\' || w[0] == L'/'))) {
                *s = 0;
                if (!CreateDirectoryW(w, NULL) && GetLastError() != ERROR_ALREADY_EXISTS) rc = -1;
                *s = c;
            }
            if (!c) break;
        }
    }
    if (rc) {   // a failure on a prefix (such as a share root) does not matter if the folder now exists
        const DWORD a = GetFileAttributesW(w);
        rc = a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) ? 0 : -1;
    }
    free(w);
    return rc;
}

int64_t qw_path_size(const char *path) {
    wchar_t *w = widen(path);
    if (!w) return -1;
    WIN32_FILE_ATTRIBUTE_DATA d;
    const BOOL ok = GetFileAttributesExW(w, GetFileExInfoStandard, &d);
    free(w);
    if (!ok || (d.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return -1;
    return (int64_t) (((uint64_t) d.nFileSizeHigh << 32) | d.nFileSizeLow);
}

int64_t qw_disk_free(const char *path) {
    wchar_t *w = widen(path);
    if (!w) return -1;
    ULARGE_INTEGER avail;
    const BOOL ok = GetDiskFreeSpaceExW(w, &avail, NULL, NULL);
    free(w);
    return ok ? (int64_t) avail.QuadPart : -1;
}

int qw_path_exists(const char *path) {
    wchar_t *w = widen(path);
    if (!w) return 0;
    const DWORD a = GetFileAttributesW(w);
    free(w);
    return a != INVALID_FILE_ATTRIBUTES;
}

// ---------------------------------------------------------------- Ctrl-C

// The console runs this handler on a thread of its own. The first Ctrl-C only sets the flag; returning
// FALSE for the second passes it on to the default handler, which ends the process.
//
// A typed Ctrl-C also makes a pending console read return, but Ctrl-Break, or a Ctrl-C sent by another
// program, only runs the handler. So while a line is being read the handler also types an Enter into the
// console to wake the read; the reader then discards it (g_handler_busy: until the Enter is written).
static volatile LONG g_interrupted;
static volatile LONG g_handler_installed;
static volatile LONG g_reading;
static volatile LONG g_handler_busy;

static void wake_console_read(void) {
    HANDLE h = CreateFileW(L"CONIN$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, 0, NULL);
    if (h == INVALID_HANDLE_VALUE) return;
    INPUT_RECORD r[2];
    memset(r, 0, sizeof r);
    for (int i = 0; i < 2; i++) {
        r[i].EventType = KEY_EVENT;
        r[i].Event.KeyEvent.bKeyDown = i == 0;
        r[i].Event.KeyEvent.wRepeatCount = 1;
        r[i].Event.KeyEvent.wVirtualKeyCode = VK_RETURN;
        r[i].Event.KeyEvent.uChar.UnicodeChar = L'\r';
    }
    DWORD w;
    WriteConsoleInputW(h, r, 2, &w);
    CloseHandle(h);
}

static BOOL WINAPI on_ctrl(DWORD type) {
    if (type != CTRL_C_EVENT && type != CTRL_BREAK_EVENT) return FALSE;
    InterlockedExchange(&g_handler_busy, 1);
    const int first = InterlockedCompareExchange(&g_interrupted, 1, 0) == 0;
    if (first && InterlockedCompareExchange(&g_reading, 0, 0)) wake_console_read();
    InterlockedExchange(&g_handler_busy, 0);
    return first;
}

void qw_interrupt_install(void) {
    if (InterlockedExchange(&g_handler_installed, 1)) return;
    SetConsoleCtrlHandler(NULL, FALSE);   // a parent may have started us with Ctrl-C ignored
    SetConsoleCtrlHandler(on_ctrl, TRUE);
}

int  qw_interrupted(void) { return InterlockedCompareExchange(&g_interrupted, 0, 0) != 0; }
void qw_interrupt_clear(void) { InterlockedExchange(&g_interrupted, 0); }

// ---------------------------------------------------------------- line input

static long read_line_stdio(FILE *f, char **buf, size_t *cap) {
    size_t n = 0;
    for (;;) {
        if (*cap - n < 2) {
            *cap = *cap ? *cap * 2 : 4096;
            *buf = realloc(*buf, *cap);
            if (!*buf) QW_DIE("out of memory reading input");
        }
        const size_t room = QW_MIN(*cap - n, (size_t) 1 << 30);
        if (!fgets(*buf + n, (int) room, f)) {
            if (!n || qw_interrupted()) return -1;
            break;
        }
        n += strlen(*buf + n);
        if (n && (*buf)[n - 1] == '\n') { (*buf)[--n] = 0; break; }
    }
    if (n && (*buf)[n - 1] == '\r') (*buf)[--n] = 0;
    return (long) n;
}

// A console line, read as UTF-16 (the only way typed non-English text arrives intact) and converted.
// A typed Ctrl-C makes ReadConsoleW return at once with nothing read, while the handler runs on its own
// thread: wait briefly for it to set the flag before deciding between Ctrl-C and end of input.
static wchar_t *g_wline;
static size_t g_wcap;

static long console_interrupted(HANDLE h) {
    while (InterlockedCompareExchange(&g_handler_busy, 0, 0)) Sleep(1);
    FlushConsoleInputBuffer(h);   // drop the Enter the handler typed to wake the read
    return -1;
}

static long read_line_console(HANDLE h, char **buf, size_t *cap) {
    size_t n = 0;
    if (qw_interrupted()) return -1;
    InterlockedExchange(&g_reading, 1);
    for (;;) {
        if (g_wcap - n < 4096) {
            g_wcap = g_wcap ? g_wcap * 2 : 16384;
            g_wline = realloc(g_wline, g_wcap * sizeof(wchar_t));
            if (!g_wline) QW_DIE("out of memory reading input");
        }
        DWORD got = 0;
        const BOOL ok = ReadConsoleW(h, g_wline + n, (DWORD) QW_MIN(g_wcap - n - 1, (size_t) 32768), &got, NULL);
        if (!ok || !got) {
            for (int i = 0; i < 250 && !qw_interrupted(); i++) Sleep(1);
            InterlockedExchange(&g_reading, 0);
            if (qw_interrupted()) return console_interrupted(h);
            if (!n) return -1;
            break;
        }
        n += got;
        if (qw_interrupted()) { InterlockedExchange(&g_reading, 0); return console_interrupted(h); }
        if (g_wline[n - 1] == L'\n') { n--; break; }
    }
    InterlockedExchange(&g_reading, 0);
    if (qw_interrupted()) return console_interrupted(h);
    if (n && g_wline[n - 1] == L'\r') n--;
    if (n == 1 && g_wline[0] == 0x1A) return -1;   // Ctrl-Z, Enter: end of input, as cmd.exe treats it
    const int m = n ? WideCharToMultiByte(CP_UTF8, 0, g_wline, (int) n, NULL, 0, NULL, NULL) : 0;
    if (*cap < (size_t) m + 1) {
        *cap = (size_t) m + 1;
        *buf = realloc(*buf, *cap);
        if (!*buf) QW_DIE("out of memory reading input");
    }
    if (m) WideCharToMultiByte(CP_UTF8, 0, g_wline, (int) n, *buf, m, NULL, NULL);
    (*buf)[m] = 0;
    return m;
}

long qw_read_line(FILE *f, char **buf, size_t *cap) {
    if (f == stdin) {
        HANDLE h = (HANDLE) _get_osfhandle(_fileno(stdin));
        DWORD mode;
        if (h && h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) return read_line_console(h, buf, cap);
    }
    return read_line_stdio(f, buf, cap);
}

// ---------------------------------------------------------------- files

// Opened for overlapped I/O: with a plain (synchronous) handle Windows serializes all reads on it,
// and the expert loader runs several reads on one file at once.
struct qw_file { HANDLE h; int direct; };

qw_file *qw_file_open(const char *path, int direct) {
    wchar_t *w = widen(path);
    if (!w) return NULL;
    HANDLE h = INVALID_HANDLE_VALUE;
    if (direct)
        h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, NULL);
    if (h == INVALID_HANDLE_VALUE) {   // some file systems refuse unbuffered reads
        direct = 0;
        h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                        FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
    }
    free(w);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    qw_file *f = malloc(sizeof *f);
    f->h = h;
    f->direct = direct;
    return f;
}

void qw_file_close(qw_file *f) { if (f) { CloseHandle(f->h); free(f); } }

int64_t qw_file_size(qw_file *f) {
    LARGE_INTEGER s;
    return GetFileSizeEx(f->h, &s) ? (int64_t) s.QuadPart : -1;
}

// one event per reading thread, made on its first read and kept for the life of the process
static _Thread_local HANDLE t_read_event;

int qw_file_read(qw_file *f, void *buf, size_t size, int64_t off) {
    if (!t_read_event && !(t_read_event = CreateEventW(NULL, TRUE, FALSE, NULL))) return -1;
    char *p = buf;
    while (size) {
        const DWORD want = (DWORD) QW_MIN(size, (size_t) 1 << 30);   // a multiple of 4 KB, as unbuffered reads need
        OVERLAPPED ov;
        memset(&ov, 0, sizeof ov);
        ov.Offset = (DWORD) off;
        ov.OffsetHigh = (DWORD) ((uint64_t) off >> 32);
        ov.hEvent = t_read_event;
        DWORD got = 0;
        if (!ReadFile(f->h, p, want, NULL, &ov) && GetLastError() != ERROR_IO_PENDING) return -1;
        if (!GetOverlappedResult(f->h, &ov, &got, TRUE) || !got) return -1;   // includes end of file
        p += got; size -= got; off += got;
    }
    return 0;
}

const void *qw_mmap(const char *path, size_t *size) {
    wchar_t *w = widen(path);
    if (!w) return NULL;
    HANDLE h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    free(w);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER s;
    if (!GetFileSizeEx(h, &s) || !s.QuadPart) { CloseHandle(h); return NULL; }
    HANDLE m = CreateFileMappingW(h, NULL, PAGE_READONLY, 0, 0, NULL);
    CloseHandle(h);   // the mapping keeps the file open
    if (!m) return NULL;
    void *p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(m);   // and the view keeps the mapping
    if (!p) return NULL;
    *size = (size_t) s.QuadPart;
    return p;
}

void qw_munmap(const void *p, size_t size) { (void) size; UnmapViewOfFile(p); }

// Read a whole file into private memory: resident, never paged back to the file. Read unbuffered
// where possible so the file is not also kept in the OS file cache.
const void *qw_load_anon(const char *path, size_t *size) {
    wchar_t *w = widen(path);
    if (!w) return NULL;
    int direct = 1;
    HANDLE h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (h == INVALID_HANDLE_VALUE) {
        direct = 0;
        h = CreateFileW(w, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    }
    free(w);
    if (h == INVALID_HANDLE_VALUE) return NULL;
    LARGE_INTEGER s;
    if (!GetFileSizeEx(h, &s)) { CloseHandle(h); return NULL; }
    const size_t n = (size_t) s.QuadPart, cap = (n + 65535) / 65536 * 65536;   // room to read the last 4 KB block whole
    char *p = VirtualAlloc(NULL, cap ? cap : 65536, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) { CloseHandle(h); return NULL; }
    for (size_t off = 0; off < n;) {
        size_t want = QW_MIN(n - off, (size_t) 64 << 20);
        if (direct) want = (want + 4095) / 4096 * 4096;
        DWORD got = 0;
        if (!ReadFile(h, p + off, (DWORD) want, &got, NULL) || !got) {
            CloseHandle(h);
            VirtualFree(p, 0, MEM_RELEASE);
            return NULL;
        }
        off += got;
    }
    CloseHandle(h);
    DWORD old;
    VirtualProtect(p, cap ? cap : 65536, PAGE_READONLY, &old);
    *size = n;
    return p;
}

void qw_unload_anon(const void *p, size_t size) { (void) size; VirtualFree((void *) p, 0, MEM_RELEASE); }

size_t qw_anon_discard(const void *p, size_t len) {
    const uintptr_t a = ((uintptr_t) p + 4095) & ~(uintptr_t) 4095, b = ((uintptr_t) p + len) & ~(uintptr_t) 4095;
    if (b <= a) return 0;
    if (!VirtualFree((void *) a, b - a, MEM_DECOMMIT)) return 0;
    return b - a;
}

// ---------------------------------------------------------------- CPUs

int qw_cpu_count(void) {
    DWORD_PTR pm, sm;
    if (GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) && pm) return __builtin_popcountll((unsigned long long) pm);
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    return (int) si.dwNumberOfProcessors;
}

// Physical cores in this process's affinity mask (processor group 0: up to 64 logical CPUs, any laptop);
// perf_only counts only the cores of the highest efficiency class (the performance cores of a hybrid
// CPU; on other CPUs every core has class 0).
static int count_cores(int perf_only) {
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, NULL, &len);
    char *b = len ? malloc(len) : NULL;
    if (!b || !GetLogicalProcessorInformationEx(RelationProcessorCore, (SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) b, &len)) {
        free(b);
        return 0;
    }
    DWORD_PTR pm = 0, sm;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &pm, &sm) || !pm) pm = ~(DWORD_PTR) 0;
    int n = 0, top = -1;
    for (int pass = 0; pass < 2; pass++) {
        for (DWORD off = 0; off < len;) {
            const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *e = (const void *) (b + off);
            off += e->Size;
            const PROCESSOR_RELATIONSHIP *pr = &e->Processor;
            if (pr->GroupMask[0].Group != 0 || !(pr->GroupMask[0].Mask & pm)) continue;
            const int cls = ((const BYTE *) &pr->Flags)[1];   // EfficiencyClass: the byte after Flags (older MinGW headers call it Reserved[0])
            if (pass == 0) top = QW_MAX(top, cls);
            else if (!perf_only || cls == top) n++;
        }
    }
    free(b);
    return n;
}

int qw_cpu_physical_count(void) { const int n = count_cores(0); return n > 0 ? n : qw_cpu_count(); }
int qw_cpu_perf_count(void) { const int n = count_cores(1); return n > 0 ? n : qw_cpu_physical_count(); }

// ---------------------------------------------------------------- threads

// Linux threads get an 8 MB stack; give Windows threads the same room (reserved, not committed)
#define THREAD_STACK (8u << 20)

struct qw_thread { HANDLE h; };
struct qw_mutex { SRWLOCK l; };
struct qw_cond { CONDITION_VARIABLE c; };

typedef struct { void (*fn)(void *); void *arg; } thread_start;
static unsigned __stdcall thread_tramp(void *p) { thread_start s = *(thread_start *) p; free(p); s.fn(s.arg); return 0; }

static HANDLE start_thread(unsigned (__stdcall *fn)(void *), void *arg) {
    const uintptr_t h = _beginthreadex(NULL, THREAD_STACK, fn, arg, STACK_SIZE_PARAM_IS_A_RESERVATION, NULL);
    if (!h) QW_DIE("cannot start a thread");
    return (HANDLE) h;
}

qw_thread *qw_thread_start(void (*fn)(void *), void *arg) {
    qw_thread *t = malloc(sizeof *t);
    thread_start *s = malloc(sizeof *s);
    s->fn = fn; s->arg = arg;
    t->h = start_thread(thread_tramp, s);
    return t;
}
void qw_thread_join(qw_thread *t) { WaitForSingleObject(t->h, INFINITE); CloseHandle(t->h); free(t); }
qw_mutex *qw_mutex_new(void) { qw_mutex *m = malloc(sizeof *m); InitializeSRWLock(&m->l); return m; }
void qw_mutex_lock(qw_mutex *m) { AcquireSRWLockExclusive(&m->l); }
void qw_mutex_unlock(qw_mutex *m) { ReleaseSRWLockExclusive(&m->l); }
qw_cond *qw_cond_new(void) { qw_cond *c = malloc(sizeof *c); InitializeConditionVariable(&c->c); return c; }
void qw_cond_wait(qw_cond *c, qw_mutex *m) { SleepConditionVariableSRW(&c->c, &m->l, INFINITE, 0); }
void qw_cond_broadcast(qw_cond *c) { WakeAllConditionVariable(&c->c); }
// SRW locks and condition variables need no cleanup on Windows
void qw_mutex_free(qw_mutex *m) { free(m); }
void qw_cond_free(qw_cond *c) { free(c); }

// Worker pool, as on Linux: workers spin briefly on the job generation, then sleep on a condition variable.
static struct {
    int n;
    HANDLE *threads;
    SRWLOCK mu;
    CONDITION_VARIABLE cv;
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

static unsigned __stdcall pool_main(void *arg) {
    const int id = (int) (intptr_t) arg;
    int seen = P.gen0;
    for (;;) {
        int spins = 0;
        while (atomic_load_explicit(&P.gen, memory_order_acquire) == seen) {
            if (++spins < 20000) { _mm_pause(); continue; }
            AcquireSRWLockExclusive(&P.mu);
            atomic_fetch_add(&P.sleeping, 1);
            while (atomic_load(&P.gen) == seen && !P.stop) SleepConditionVariableSRW(&P.cv, &P.mu, INFINITE, 0);
            atomic_fetch_sub(&P.sleeping, 1);
            ReleaseSRWLockExclusive(&P.mu);
            spins = 0;
        }
        if (P.stop) return 0;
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
    InitializeSRWLock(&P.mu);
    InitializeConditionVariable(&P.cv);
    P.threads = calloc((size_t) n, sizeof(HANDLE));
    for (int i = 1; i < n; i++) P.threads[i] = start_thread(pool_main, (void *) (intptr_t) i);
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
        AcquireSRWLockExclusive(&P.mu);
        WakeAllConditionVariable(&P.cv);
        ReleaseSRWLockExclusive(&P.mu);
    }
    pool_work(0);
    while (atomic_load_explicit(&P.done, memory_order_acquire) < P.n - 1) _mm_pause();
}

void qw_pool_shutdown(void) {
    if (P.n <= 1) return;
    AcquireSRWLockExclusive(&P.mu);
    P.stop = 1;
    atomic_fetch_add(&P.gen, 1);
    WakeAllConditionVariable(&P.cv);
    ReleaseSRWLockExclusive(&P.mu);
    for (int i = 1; i < P.n; i++) { WaitForSingleObject(P.threads[i], INFINITE); CloseHandle(P.threads[i]); }
    free(P.threads);
    P.n = 0;
}
