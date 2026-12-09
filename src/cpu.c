// CPU feature check and kernel dispatch. Built for plain x86-64 so it runs on any CPU and can
// print a clear message instead of dying on an illegal instruction.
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
    else qw_kernels_init_avx2(&qw_k);
}
