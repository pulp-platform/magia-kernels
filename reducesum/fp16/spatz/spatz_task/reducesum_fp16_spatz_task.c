// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include "tile.h"
#include "reducesum_fp16_spatz_params.h"

/*
 * Sums 'reduce_dim' rows of 'inner_dim' elements each. Every lane keeps an FP32 accumulator,
 * seeded with row 0 and adding the rows in ascending order, and rounds to FP16 once at the
 * store: the same association as the scalar fallback below (and MAPS's scalar ReduceSum), so
 * the result does not depend on which path a row takes.
 * Register use: v0 (e32/m8) accumulator, v8 and v12 (e16/m4) loads, v16 (e16/m4) narrowed result.
 */
static inline void reduce_sum_core(const _Float16 *src, _Float16 *dst, const size_t reduce_dim, const size_t inner_dim)
{
    const _Float16 neg_zero = -0.0f;
    size_t avl = inner_dim;
    size_t vl;

    for (; avl > 0; avl -= vl) {
        const size_t col = inner_dim - avl;

        asm volatile ("vsetvli %0, %1, e16, m4, ta, ma" : "=r"(vl) : "r"(avl));
        asm volatile ("vle16.v v8, (%0)" :: "r"(src + col));
        /* Widen row 0 by adding -0.0, the exact identity (-0 + x == x for every x, -0 included,
         * where +0 would turn a -0 seed into +0). Not vfwcvt.f.f.v: the MAGIA v4 GVSoC model does
         * not decode it and traps with an illegal instruction. */
        asm volatile ("vfwadd.vf v0, v8, %0" :: "f"(neg_zero));

        /* Loads alternate between v12 and v8 so that a load never overwrites the register the
         * previous vfwadd may still be reading (WAR hazard). Breaks on an odd leftover. */
        for (size_t r = 1; r < reduce_dim; r += 2) {
            asm volatile ("vle16.v v12, (%0)" :: "r"(src + (r * inner_dim) + col));
            asm volatile ("vfwadd.wv v0, v0, v12");
            if (r + 1 >= reduce_dim)
                break;
            asm volatile ("vle16.v v8, (%0)" :: "r"(src + ((r + 1) * inner_dim) + col));
            asm volatile ("vfwadd.wv v0, v0, v8");
        }

        /* vfncvt (CONV, 2 cycles) reads the last vfwadd (ADDMUL, 3 cycles): fence. Its result goes
         * to v16, which no load above touches. */
        asm volatile (SPATZ_FPU_FENCE "vfncvt.f.f.w v16, v0");
        asm volatile ("vse16.v v16, (%0)" SPATZ_VST_FENCE :: "r"(dst + col) : "memory");
    }
}

/* Same FP32 accumulation order as MAPS's scalar implementation. Used when the
 * vector accesses would not be 4-byte aligned. */
static inline void reduce_sum_core_scalar(const _Float16 *src, _Float16 *dst, const size_t reduce_dim, const size_t inner_dim)
{
    for (size_t i = 0; i < inner_dim; i++) {
        float acc = src[i];

        for (size_t r = 1; r < reduce_dim; r++)
            acc += src[(r * inner_dim) + i];

        dst[i] = acc;
    }
}

/* The Spatz VLSU corrupts vector accesses to non-aligned addresses. Within a row
 * the unit-stride accesses keep the alignment of its base (VLMAX is even), but the
 * loads step by inner_dim between rows, so that has to be even as well. */
static inline int reduce_sum_vector_safe(const _Float16 *src, const _Float16 *dst, const size_t inner_dim)
{
    if ((inner_dim % 2) != 0)
        return 0;

    return (((uintptr_t)src & 3u) == 0) && (((uintptr_t)dst & 3u) == 0);
}

int reducesum_fp16_spatz_task(void)
{
    volatile reducesum_fp16_spatz_params_t *params;
    uintptr_t params_addr;

    const _Float16 *src;
    _Float16 *dst;
    uint32_t reduce_dim;
    uint32_t inner_dim;
    uint32_t outer_len;

    params_addr = mmio32(SPATZ_DATA);
    params = (volatile reducesum_fp16_spatz_params_t *) params_addr;

    src = (_Float16 *) params->shard_X;
    dst = (_Float16 *) params->shard_Y;
    reduce_dim = params->reduce_dim;
    inner_dim = params->inner_dim;
    outer_len = params->outer_len;

    uint32_t in_stride  = reduce_dim * inner_dim;
    uint32_t out_stride = inner_dim;

    for (uint32_t o = 0; o < outer_len; o++) {
        const _Float16 *row_src = src + (o * in_stride);
        _Float16 *row_dst = dst + (o * out_stride);

        if (reduce_sum_vector_safe(row_src, row_dst, inner_dim))
            reduce_sum_core(row_src, row_dst, reduce_dim, inner_dim);
        else
            reduce_sum_core_scalar(row_src, row_dst, reduce_dim, inner_dim);
    }

    return 0;
}
