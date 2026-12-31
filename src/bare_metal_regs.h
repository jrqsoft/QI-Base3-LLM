#pragma once

// ============================================================================
// Lumina Local -> QI — Bare-Metal ARM64 Register & Inline Discipline
//
// ARM64 AAPCS64 Caller-Saved Scratch Register Map (zero push/pop in leaf code):
//   Memory pointers / offsets : x9, x10, x11
//   Arithmetic / strides      : x12, x13, x14
//   Loop counters             : x15, x5, x6, x7
//   SIMD scratch vectors      : v0..v7, v16..v31 (NEVER touch v8..v15 in leaf)
//
// Rules enforced across hot kernels:
//   1. Leaf helpers use BM_ALWAYS_INLINE so the compiler emits 0 BL calls and
//      0 stp/ldp stack frames inside inner loops.
//   2. Restrict-qualified 64-byte aligned pointers eliminate alias reload stalls.
// ============================================================================

#if defined(__GNUC__) || defined(__clang__)
#define BM_ALWAYS_INLINE static inline __attribute__((always_inline))
#define BM_HOT           __attribute__((hot))
#define BM_NOINLINE      __attribute__((noinline))
#define BM_RESTRICT      __restrict__
#define BM_LIKELY(x)     __builtin_expect(!!(x), 1)
#define BM_UNLIKELY(x)   __builtin_expect(!!(x), 0)
#define BM_ALIGN64       __attribute__((aligned(64)))
#define BM_PREFETCH_R(p) __builtin_prefetch((p), 0, 3)
#define BM_PREFETCH_W(p) __builtin_prefetch((p), 1, 3)
#else
#define BM_ALWAYS_INLINE static inline
#define BM_HOT
#define BM_NOINLINE
#define BM_RESTRICT
#define BM_LIKELY(x)     (x)
#define BM_UNLIKELY(x)   (x)
#define BM_ALIGN64
#define BM_PREFETCH_R(p) ((void)0)
#define BM_PREFETCH_W(p) ((void)0)
#endif
