/*
 * QI — Queiroz Intelligence
 * qi_bare_metal.h — Bare-Metal Register Discipline & Top-Down OS-Safe CPU Pinning
 *
 * Two rules to kill wasted push/pop cycles:
 *
 * 1. Hardware/OS context-switch hygiene (from JRQ Soft / Q64P):
 *    Never hijack CPU 0 or CPU 1 when >= 4 logical CPUs exist.
 *    CPU 0 / CPU 1 handle Android/Linux housekeeping, timer IRQs, UFS/block IRQs,
 *    and UI/compositor scheduling. Scanning TOP-DOWN (ncpu - 1 .. os_reserved)
 *    with distinct L2 cache IDs puts hot compute & Flash-as-RAM I/O workers on
 *    dedicated Performance/Prime cores (ARM64 big.LITTLE) without triggering
 *    kernel context switches (register push/pop storms).
 *
 * 2. Compiler register discipline (leaf hot-paths, zero stack-frame spill):
 *    Keep hot loops as leaf functions using caller-saved registers only
 *    (x86_64: rax..r11; ARM64: x0..x15 / v0..v7), __restrict__ pointers,
 *    always_inline helpers, and branch hints so the compiler emits ZERO
 *    callee-saved push/pop prologue/epilogue in the critical path.
 */

#ifndef QI_BARE_METAL_H
#define QI_BARE_METAL_H

#include "bare_metal_regs.h"
#include <stdalign.h>
#include <stdint.h>
#include <stdio.h>

#if defined(__linux__) || defined(__ANDROID__)
#  include <pthread.h>
#  include <sched.h>
#  include <unistd.h>
#endif

/* ---- Compiler bare-metal hints (backed by Lumina bare_metal.h) ---- */

#define QI_CACHE_LINE    64
#define QI_FORCE_INLINE  BM_ALWAYS_INLINE
#define QI_HOT           BM_HOT
#define QI_NOINLINE      BM_NOINLINE
#define QI_RESTRICT      BM_RESTRICT
#define QI_LIKELY(x)     BM_LIKELY(x)
#define QI_UNLIKELY(x)   BM_UNLIKELY(x)
#define QI_PREFETCH_L1(p) BM_PREFETCH_R(p)
#define QI_PREFETCH_W(p)  BM_PREFETCH_W(p)

#if defined(__GNUC__) || defined(__clang__)
#  define QI_PREFETCH_L2(p) __builtin_prefetch((const void *)(p), 0, 2)
#  define QI_COMPILER_BARRIER() __asm__ volatile("" ::: "memory")
#else
#  define QI_PREFETCH_L2(p) ((void)0)
#  define QI_COMPILER_BARRIER() ((void)0)
#endif

/* Pause hint for spin-wait loops (prevents pipeline flush / power waste) */
QI_FORCE_INLINE void qi_cpu_relax(void) {
#if defined(__aarch64__) || defined(__arm__)
    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#else
    QI_COMPILER_BARRIER();
#endif
}

/* ---- Top-Down, OS-Safe CPU Pinning (Never touch CPU 0 / CPU 1 on >= 4 cores) ---- */

QI_FORCE_INLINE int qi_bm_online_cpus(void) {
#if defined(__linux__) || defined(__ANDROID__)
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
#else
    return 1;
#endif
}

QI_FORCE_INLINE int qi_bm_os_reserved_cpus(int ncpu) {
    if (ncpu >= 4) return 2; /* Keep CPU 0 and CPU 1 free for OS/IRQ/UI */
    if (ncpu == 3) return 1; /* Keep CPU 0 free */
    return 0;
}

QI_FORCE_INLINE int qi_bm_read_l2_id(int cpu) {
#if defined(__linux__) || defined(__ANDROID__)
    char path[128];
    snprintf(path, sizeof(path),
             "/sys/devices/system/cpu/cpu%d/cache/index2/id", cpu);
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int id = -1;
    if (fscanf(f, "%d", &id) != 1) id = -1;
    fclose(f);
    return id;
#else
    (void)cpu;
    return -1;
#endif
}

/*
 * Pick `count` CPUs scanning TOP-DOWN from (ncpu - 1) down to os_reserved,
 * preferring distinct L2 cache clusters first so Compute and Flash-I/O
 * workers never evict each other's L1/L2 lines or stall OS cores 0/1.
 */
static inline void qi_bm_pick_top_down_cpus(int *out_cpus, int count) {
    int ncpu = qi_bm_online_cpus();
    int min_cpu = qi_bm_os_reserved_cpus(ncpu);
    int picked = 0;
    int used_l2[64];
    int used_l2_n = 0;

    if (count <= 0) return;
    if (ncpu <= 1) {
        for (int i = 0; i < count; ++i) out_cpus[i] = 0;
        return;
    }

    /* Pass 1: Top-down with distinct L2 cache IDs */
    for (int cpu = ncpu - 1; cpu >= min_cpu && picked < count; --cpu) {
        int l2 = qi_bm_read_l2_id(cpu);
        int dup_l2 = 0;
        if (l2 >= 0) {
            for (int k = 0; k < used_l2_n; ++k) {
                if (used_l2[k] == l2) {
                    dup_l2 = 1;
                    break;
                }
            }
        }
        if (!dup_l2) {
            out_cpus[picked++] = cpu;
            if (l2 >= 0 && used_l2_n < 64) used_l2[used_l2_n++] = l2;
        }
    }

    /* Pass 2: Remaining top-down cores >= min_cpu */
    for (int cpu = ncpu - 1; cpu >= min_cpu && picked < count; --cpu) {
        int already = 0;
        for (int k = 0; k < picked; ++k) {
            if (out_cpus[k] == cpu) {
                already = 1;
                break;
            }
        }
        if (!already) out_cpus[picked++] = cpu;
    }

    /* Pass 3: Wrap inside [min_cpu .. ncpu - 1] if more workers than cores */
    int pool = ncpu - min_cpu;
    if (pool < 1) pool = 1;
    while (picked < count) {
        out_cpus[picked] = (ncpu - 1) - (picked % pool);
        ++picked;
    }
}

/* Pin calling thread to a specific core (Linux / Android Bionic compatible). */
static inline int qi_bm_pin_current_thread(int cpu_id) {
#if defined(__linux__) || defined(__ANDROID__)
    int ncpu = qi_bm_online_cpus();
    if (ncpu <= 1 || cpu_id < 0) return 0;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id % ncpu, &set);
#  if defined(__ANDROID__)
    return sched_setaffinity(0, sizeof(set), &set);
#  else
    return pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#  endif
#else
    (void)cpu_id;
    return 0;
#endif
}

#endif /* QI_BARE_METAL_H */
