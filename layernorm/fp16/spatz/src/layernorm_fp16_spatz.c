// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <errno.h>

#include "eventunit.h"
#include "idma.h"
#include "tile.h"

#include "kernels_dma_utils.h"
#include "kernels_profiling_utils.h"

#include "layernorm_fp16_spatz.h"
#include "layernorm_fp16_spatz_params.h"
#include "layernorm_fp16_spatz_task_bin.h"

#define HID get_hartid()
#define KERNEL_NAME "layernorm_fp16_spatz"

static int alloc_l1(void **params, uint32_t *input_shape, uint32_t rank, float16 epsilon)
{
    volatile layernorm_fp16_spatz_params_t *layernorm_params;
    uintptr_t shard_X;
    uintptr_t shard_Y;
    uintptr_t gamma;
    uintptr_t beta;
    uintptr_t eps;

    size_t total_rows;
    size_t shard;
    size_t left;
    size_t r_start;
    size_t r_end;
    size_t r_len;
    size_t w_len;
    size_t local_shard_size;

    /* LayerNorm normalizes over the last axis (axis == -1): the last dimension
       is the row length, the product of the leading dimensions is the number of
       rows. This is rank-agnostic (any tensor rank). */
    w_len = input_shape[rank - 1];
    total_rows = 1;
    for (uint32_t d = 0; d < rank - 1; d++)
        total_rows *= input_shape[d];

    shard = total_rows / NUM_HARTS;
    left = total_rows % NUM_HARTS;

    r_start = HID * shard + (HID < left ? HID : left);
    r_end = r_start + shard + (HID < left ? 1 : 0);
    r_len = r_end - r_start;

    local_shard_size = r_len * w_len;

    l1_alloc_init();

    layernorm_params = l1_alloc(sizeof(layernorm_fp16_spatz_params_t));
    if (!layernorm_params)
        return ENOMEM;

    shard_X = l1_alloc(local_shard_size * sizeof(float16));
    if (!shard_X)
        return ENOMEM;

    shard_Y = l1_alloc(local_shard_size * sizeof(float16));
    if (!shard_Y)
        return ENOMEM;

    gamma = l1_alloc(w_len * sizeof(float16));
    if (!gamma)
        return ENOMEM;

    beta = l1_alloc(w_len * sizeof(float16));
    if (!beta)
        return ENOMEM;

    eps = l1_alloc(sizeof(float16));
    if (!eps)
        return ENOMEM;

    layernorm_params->shard_X = shard_X;
    layernorm_params->shard_Y = shard_Y;
    layernorm_params->gamma   = gamma;
    layernorm_params->beta    = beta;
    layernorm_params->eps     = eps;
    layernorm_params->r_start = (uint32_t) r_start;
    layernorm_params->r_len   = (uint32_t) r_len;
    layernorm_params->w_len   = (uint32_t) w_len;

    *params = (void *) layernorm_params;

    return 0;
}

/*
 * The tile's rows are one contiguous run of X, so a single transfer stages them, and the
 * task indexes L1 by the local row. There is no shard_Y prefill: the task writes every
 * element of every row it owns.
 */
static int init_input_params(void *params, const float16 *X, const float16 *scale, const float16 *B, const float16 epsilon)
{
    volatile layernorm_fp16_spatz_params_t *layernorm_params;
    uint32_t w_len;

    layernorm_params = (volatile layernorm_fp16_spatz_params_t *) params;
    w_len = layernorm_params->w_len;

    kdma_in((uintptr_t)(X + (uintptr_t)layernorm_params->r_start * w_len),
            layernorm_params->shard_X,
            (uintptr_t)layernorm_params->r_len * w_len * sizeof(float16));

    kdma_in((uintptr_t)scale, layernorm_params->gamma, w_len * sizeof(float16));
    kdma_in((uintptr_t)B, layernorm_params->beta, w_len * sizeof(float16));

    mmio_fp16(layernorm_params->eps) = epsilon;

    return 0;
}

static int offload_spatz_task(void *params)
{
    int ret;


    spatz_run_task_with_params(LAYERNORM_FP16_SPATZ_TASK, (uint32_t)params);

    ret = eu_spatz_wait(WFE);
    if (ret == 0) {
        printf("[CV32 (%d)] [%s] Wait on Spatz task completion failed with error: %d\n", HID, KERNEL_NAME, ret);
        goto exit;
    }

    ret = spatz_get_exit_code();

exit:
    return ret;
}

/* Mirror of the staging: one contiguous run back out. */
static int store_result(void *params, float16 *Y)
{
    volatile layernorm_fp16_spatz_params_t *layernorm_params;
    uint32_t w_len;

    layernorm_params = (volatile layernorm_fp16_spatz_params_t *) params;
    w_len = layernorm_params->w_len;

    kdma_out((uintptr_t)(Y + (uintptr_t)layernorm_params->r_start * w_len),
             layernorm_params->shard_Y,
             (uintptr_t)layernorm_params->r_len * w_len * sizeof(float16));

    return 0;
}

/*
 * LayerNorm over the last axis on this tile's Spatz, for operands that are already in this tile's
 * L1: no sharding across tiles, no L1 allocation and no L2 transfers.
 */
void MAGIA_layernorm_fp16_spatz_l1(const float16 *X,
                                   const float16 *scale,
                                   const float16 *B,
                                   const float16 epsilon,
                                   uint32_t *input_shape,
                                   uint32_t rank,
                                   float16 *Y)
{
    uint32_t w_len = input_shape[rank - 1];
    uint32_t rows  = 1;
    int ret;

    for (uint32_t d = 0; d < rank - 1; d++)
        rows *= input_shape[d];

    volatile float16 eps                          = epsilon;
    volatile layernorm_fp16_spatz_params_t params = {
        .shard_X    = (uintptr_t)X,
        .shard_Y    = (uintptr_t)Y,
        .gamma      = (uintptr_t)scale,
        .beta       = (uintptr_t)B,
        .eps        = (uintptr_t)&eps,
        .r_start    = 0,
        .r_len      = rows,
        .w_len      = w_len,
        .input_len  = rows * w_len,
        .output_len = rows * w_len,
    };

    ret = offload_spatz_task((void *)&params);
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Spatz task offloading failed with error: %d\n",
               HID,
               KERNEL_NAME,
               ret);
    }
}

void MAGIA_layernorm_fp16_spatz(const float16 *X, const float16 *scale, const float16 *B, const float16 epsilon, uint32_t *input_shape, uint32_t rank, float16 *Y)
{
    int ret;
    volatile layernorm_fp16_spatz_params_t *params;

    PROF_PHASE(prof_cyc_alloc, ret, alloc_l1(&params, input_shape, rank, epsilon));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] L1 allocation failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    /* More tiles than rows: nothing staged, nothing offloaded, nothing written back. */
    if (params->r_len == 0)
        return;


    PROF_PHASE(prof_cyc_data_in, ret, init_input_params(params, X, scale, B, epsilon));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Params initialization failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    PROF_PHASE(prof_cyc_compute, ret, offload_spatz_task(params));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Spatz task offloading failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    PROF_PHASE(prof_cyc_data_out, ret, store_result(params, Y));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Result write back failed with error: %d\n", HID, KERNEL_NAME, ret);
    }
}
