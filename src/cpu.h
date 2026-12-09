#ifndef QW_CPU_H
#define QW_CPU_H
int  qw_cpu_has_avx2(void);
int  qw_cpu_has_avxvnni(void);
void qw_cpu_check_or_die(void);
void qw_cpu_init_kernels(int force_scalar);
#endif
