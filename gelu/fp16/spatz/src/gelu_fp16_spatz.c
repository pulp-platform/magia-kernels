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

#include "gelu_fp16_spatz.h"
#include "gelu_fp16_spatz_params.h"
#include "gelu_fp16_spatz_task_bin.h"

#define HID get_hartid()
#define KERNEL_NAME "gelu_fp16_spatz"

static int alloc_l1(void **params, uint32_t size)
{
    volatile gelu_fp16_spatz_params_t *gelu_params;
    uintptr_t shard_X;
    uintptr_t shard_Y;

    uint32_t shard;
    uint32_t left;
    uint32_t start;
    uint32_t end;
    uint32_t len;

    shard = size / NUM_HARTS;
    left  = size % NUM_HARTS;
    start = HID * shard + (HID < left ? HID : left);
    end   = start + shard + (HID < left ? 1 : 0);
    len   = end - start;

    l1_alloc_init();

    gelu_params = l1_alloc(sizeof(gelu_fp16_spatz_params_t));
    if (!gelu_params)
        return ENOMEM;

    shard_X = l1_alloc(len * sizeof(float16));
    if (!shard_X)
        return ENOMEM;

    shard_Y = l1_alloc(len * sizeof(float16));
    if (!shard_Y)
        return ENOMEM;

    gelu_params->shard_X = shard_X;
    gelu_params->shard_Y = shard_Y;
    gelu_params->start   = start;
    gelu_params->len     = len;
    gelu_params->end     = end;

    *params = (void *) gelu_params;

    return 0;
}

/* The shard is a contiguous element range, so one transfer covers it. No shard_Y prefill:
 * the task writes every element of the shard. */
static int init_input_params(void *params, const float16 *X)
{
    volatile gelu_fp16_spatz_params_t *gelu_params;

    gelu_params = (volatile gelu_fp16_spatz_params_t *) params;

    kdma_in((uintptr_t)(X + gelu_params->start),
            gelu_params->shard_X,
            gelu_params->len * sizeof(float16));

    return 0;
}

static int offload_spatz_task(void *params)
{
    int ret;

    spatz_run_task_with_params(GELU_FP16_SPATZ_TASK, (uint32_t)params);

    ret = eu_spatz_wait(WFE);
    if (ret == 0) {
        printf("[CV32 (%d)] [%s] Wait on Spatz task completion failed with error: %d\n", HID, KERNEL_NAME, ret);
        goto exit;
    }

    ret = spatz_get_exit_code();

exit:
    return ret;
}

static int store_result(void *params, float16 *dst)
{
    volatile gelu_fp16_spatz_params_t *gelu_params;

    gelu_params = (volatile gelu_fp16_spatz_params_t *) params;

    kdma_out((uintptr_t)(dst + gelu_params->start),
             gelu_params->shard_Y,
             gelu_params->len * sizeof(float16));

    return 0;
}

/*
 * Y = gelu(X) on this tile's Spatz, for operands that are already in this tile's L1: no sharding
 * across tiles, no L1 allocation and no L2 transfers. Y may alias X.
 */
void MAGIA_gelu_fp16_spatz_l1(const float16 *X, float16 *Y, uint32_t size)
{
    volatile gelu_fp16_spatz_params_t params = {
        .shard_X = (uintptr_t)X,
        .shard_Y = (uintptr_t)Y,
        .start   = 0,
        .end     = size,
        .len     = size,
    };
    int ret;

    ret = offload_spatz_task((void *)&params);
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Spatz task offloading failed with error: %d\n",
               HID,
               KERNEL_NAME,
               ret);
    }
}

void MAGIA_gelu_fp16_spatz(const float16 *X, float16 *Y, uint32_t size)
{
    int ret;
    volatile gelu_fp16_spatz_params_t *params;

    PROF_PHASE(prof_cyc_alloc, ret, alloc_l1((void **)&params, size));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] L1 allocation failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    if (params->len == 0)
        return;


    PROF_PHASE(prof_cyc_data_in, ret, init_input_params((void *)params, X));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Params initialization failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    PROF_PHASE(prof_cyc_compute, ret, offload_spatz_task((void *)params));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Spatz task offloading failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    PROF_PHASE(prof_cyc_data_out, ret, store_result((void *)params, Y));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] Result write back failed with error: %d\n", HID, KERNEL_NAME, ret);
    }
}
