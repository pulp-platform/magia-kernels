// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include "tile.h"
#include "utils/spatz_recip.h"
#include "binary_bcast_fp16_spatz_params.h"

/* Unit-stride vector accesses must be 4-byte aligned. */
#define MISALIGNED(p) (((uintptr_t)(p)) & 0x2)

/*
 * Y = A - B or Y = A / B, with B broadcast per row:
 * - BINARY_BCAST_ROW:    B is one row of row_len, shared by every row of A;
 * - BINARY_BCAST_SCALAR: B holds one scalar per row of A.
 *
 * Spatz has no divider (no vfdiv, fdiv or fsqrt on MAGIA), so DIV uses the sequences from
 * spatz_recip.h: SPATZ_VFDIV_VF with the row's reciprocal for a scalar divisor,
 * SPATZ_VFDIV_VV element-wise, and spatz_div_f16 on the scalar path. The scalar path takes
 * odd rows and misaligned buffers; its division is spatz_div_f16, which can differ from the
 * vector sequences by 1 ulp (see spatz_recip.h).
 */
static inline void binary_scalar(const _Float16 *a, const _Float16 *b,
                                 _Float16 *y, size_t length, size_t step,
                                 uint32_t operation)
{
    for (size_t index = 0; index < length; ++index)
        y[index] = operation == BINARY_BCAST_SUB
            ? a[index] - b[index * step] : spatz_div_f16(a[index], b[index * step]);
}

int binary_bcast_fp16_spatz_task(void)
{
    volatile binary_bcast_fp16_spatz_params_t *params =
        (volatile binary_bcast_fp16_spatz_params_t *)mmio32(SPATZ_DATA);
    const _Float16 *a = (const _Float16 *)params->shard_A;
    const _Float16 *b = (const _Float16 *)params->shard_B;
    _Float16 *y = (_Float16 *)params->shard_Y;
    const uint32_t rows = params->rows;
    const uint32_t row_len = params->row_len;
    const uint32_t mode = params->mode;
    const uint32_t operation = params->operation;
    const int scalar_path = (row_len & 1u) != 0u || MISALIGNED(a) || MISALIGNED(y) ||
        (mode == BINARY_BCAST_ROW && MISALIGNED(b));

    for (uint32_t row = 0; row < rows; ++row) {
        const _Float16 *row_a = a + (size_t)row * row_len;
        const _Float16 *row_b = mode == BINARY_BCAST_SCALAR ? b + row : b;
        _Float16 *row_y = y + (size_t)row * row_len;
        if (scalar_path) {
            binary_scalar(row_a, row_b, row_y, row_len,
                          mode == BINARY_BCAST_SCALAR ? 0u : 1u, operation);
            continue;
        }
        /* m4: SPATZ_VFDIV_VV needs five distinct register groups (n, d, q and two scratch). */
        if (mode == BINARY_BCAST_SCALAR) {
            const _Float16 scalar = *row_b;
            const _Float16 recip = spatz_recip_f16(scalar);
            for (size_t avl = row_len, vl; avl > 0u; avl -= vl) {
                asm volatile ("vsetvli %0, %1, e16, m4, ta, ma" : "=r"(vl) : "r"(avl));
                asm volatile ("vle16.v v0, (%0)" :: "r"(row_a));
                if (operation == BINARY_BCAST_SUB)
                    asm volatile ("vfsub.vf v8, v0, %0" :: "f"(scalar));
                else
                    SPATZ_VFDIV_VF("v8", "v0", "v12", scalar, recip);
                asm volatile ("vse16.v v8, (%0)" SPATZ_VST_FENCE :: "r"(row_y) : "memory");
                row_a += vl;
                row_y += vl;
            }
        } else {
            for (size_t avl = row_len, vl; avl > 0u; avl -= vl) {
                asm volatile ("vsetvli %0, %1, e16, m4, ta, ma" : "=r"(vl) : "r"(avl));
                asm volatile ("vle16.v v0, (%0)" :: "r"(row_a));
                asm volatile ("vle16.v v4, (%0)" :: "r"(row_b));
                if (operation == BINARY_BCAST_SUB)
                    asm volatile ("vfsub.vv v8, v0, v4");
                else
                    SPATZ_VFDIV_VV("v8", "v0", "v4", "v12", "v16");
                asm volatile ("vse16.v v8, (%0)" SPATZ_VST_FENCE :: "r"(row_y) : "memory");
                row_a += vl;
                row_b += vl;
                row_y += vl;
            }
        }
    }
    return 0;
}
