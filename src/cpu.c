// CPU feature check and kernel dispatch. Built for plain x86-64 so it runs on any CPU and can
// print a clear message instead of dying on an illegal instruction.
#include <cpuid.h>
#include "common.h"
#include "cpu.h"
#include "kernels.h"

int qw_cpu_has_avx2(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

int qw_cpu_has_avxvnni(void) {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avxvnni");
}

void qw_cpu_check_or_die(void) {
    if (!qw_cpu_has_avx2()) {
        fprintf(stderr,
                "qwen4: this CPU does not support AVX2 + FMA, which the engine needs.\n"
                "Supported: Intel Haswell (2013) or newer, AMD Zen (2017) or newer, Intel N100/N200.\n");
        exit(2);
    }
}

void qw_cpu_init_kernels(int force_scalar) {
    if (force_scalar || !qw_cpu_has_avx2()) qw_kernels_init_scalar(&qw_k);
    else if (qw_cpu_has_avxvnni() && !getenv("QWEN4_NO_VNNI")) qw_kernels_init_avxvnni(&qw_k);
    else qw_kernels_init_avx2(&qw_k);
}

// the CPU's own name from CPUID (leaves 0x80000002-4), e.g. "13th Gen Intel(R) Core(TM) i5-1335U"
void qw_cpu_brand(char *buf, size_t n) {
    unsigned int r[12] = { 0 }, a, b, c, d;
    if (!n) return;
    if (!__get_cpuid(0x80000000u, &a, &b, &c, &d) || a < 0x80000004u) { snprintf(buf, n, "unknown"); return; }
    for (unsigned int i = 0; i < 3; i++) __get_cpuid(0x80000002u + i, &r[4 * i], &r[4 * i + 1], &r[4 * i + 2], &r[4 * i + 3]);
    char s[49];
    memcpy(s, r, 48);
    s[48] = 0;
    const char *p = s;
    while (*p == ' ') p++;
    size_t len = strlen(p);
    while (len && p[len - 1] == ' ') len--;   // the name is padded with spaces
    if (len) snprintf(buf, n, "%.*s", (int) len, p);
    else snprintf(buf, n, "unknown");
}
