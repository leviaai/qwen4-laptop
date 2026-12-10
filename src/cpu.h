#ifndef QW_CPU_H
#define QW_CPU_H
#include <stddef.h>
int  qw_cpu_has_avx2(void);
int  qw_cpu_has_avxvnni(void);
void qw_cpu_check_or_die(void);
void qw_cpu_init_kernels(int force_scalar);
void qw_cpu_brand(char *buf, size_t n);   // the name the CPU reports, e.g. "AMD EPYC 7282 16-Core Processor"
#endif
