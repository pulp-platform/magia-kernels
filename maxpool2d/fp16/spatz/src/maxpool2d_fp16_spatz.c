// Copyright 2026 ETH Zurich, University of Bologna and Fondazione Chips-IT.
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <errno.h>

#include "eventunit.h"
#include "tile.h"

#include "kernels_dma_utils.h"
#include "kernels_profiling_utils.h"

#include "maxpool2d_fp16_spatz.h"
#include "maxpool2d_fp16_spatz_params.h"
#include "maxpool2d_fp16_spatz_task_bin.h"

#define HID get_hartid()
#define KERNEL_NAME "maxpool2d_fp16_spatz"

static int alloc_l1(void **params, uint32_t input_shape[4], uint32_t output_shape[4])
{
    volatile maxpool2d_fp16_spatz_params_t *maxpool_params;
    uintptr_t shard_X;
    uintptr_t shard_Y;

    size_t total_channels;
    size_t shard;
    size_t left;
    size_t c_start;
    size_t c_end;
    size_t c_len;

    size_t in_hw_len;
    size_t out_hw_len;
    size_t local_in_size;
    size_t local_out_size;

    total_channels = input_shape[0] * input_shape[1];
    shard = total_channels / NUM_HARTS;
    left  = total_channels % NUM_HARTS;

    c_start = HID * shard + (HID < left ? HID : left);
    c_end   = c_start + shard + (HID < left ? 1 : 0);
    c_len   = c_end - c_start;

    in_hw_len  = input_shape[2] * input_shape[3];
    out_hw_len = output_shape[2] * output_shape[3];

    local_in_size  = c_len * in_hw_len;
    local_out_size = c_len * out_hw_len;

    l1_alloc_init();

    maxpool_params = l1_alloc(sizeof(maxpool2d_fp16_spatz_params_t));
    if (!maxpool_params)
        return ENOMEM;

    shard_X = l1_alloc(local_in_size * sizeof(float16));
    if (!shard_X)
        return ENOMEM;

    shard_Y = l1_alloc(local_out_size * sizeof(float16));
    if (!shard_Y)
        return ENOMEM;

    maxpool_params->shard_X  = shard_X;
    maxpool_params->shard_Y  = shard_Y;
    maxpool_params->c_start  = (uint32_t) c_start;
    maxpool_params->c_len    = (uint32_t) c_len;
    maxpool_params->h_in     = input_shape[2];
    maxpool_params->w_in     = input_shape[3];
    maxpool_params->h_out    = output_shape[2];
    maxpool_params->w_out    = output_shape[3];

    *params = (void *) maxpool_params;

    return 0;
}

/* The shard is a run of whole channels, so it is contiguous in X and lands contiguously
 * in L1: one transfer. shard_Y is not pre-cleared, the task writes every output element. */
static int init_input_params(void *params, const float16 *X, uint32_t kernel_h, uint32_t kernel_w, uint32_t stride_h, uint32_t stride_w, uint32_t pad_h, uint32_t pad_w)
{
    volatile maxpool2d_fp16_spatz_params_t *maxpool_params;
    uint32_t in_hw_len;

    maxpool_params = (volatile maxpool2d_fp16_spatz_params_t *) params;
    in_hw_len = maxpool_params->h_in * maxpool_params->w_in;

    kdma_in((uintptr_t) (X + (uintptr_t) maxpool_params->c_start * in_hw_len),
            maxpool_params->shard_X,
            maxpool_params->c_len * in_hw_len * sizeof(float16));

    maxpool_params->kernel_h  = kernel_h;
    maxpool_params->kernel_w  = kernel_w;
    maxpool_params->stride_h  = stride_h;
    maxpool_params->stride_w  = stride_w;
    maxpool_params->pad_h     = pad_h;
    maxpool_params->pad_w     = pad_w;

    return 0;
}

static int offload_spatz_task(void *params)
{
    int ret;

    spatz_run_task_with_params(MAXPOOL2D_FP16_SPATZ_TASK, (uint32_t)params);

    ret = eu_spatz_wait(WFE);
    if (ret == 0) {
        printf("[CV32 (%d)] [%s] Wait on Spatz task completion failed with error: %d\n", HID, KERNEL_NAME, ret);
        goto exit;
    }

    ret = spatz_get_exit_code();

exit:
    return ret;
}

static int store_result(void *params, float16 *Y)
{
    volatile maxpool2d_fp16_spatz_params_t *maxpool_params;
    uint32_t out_hw_len;

    maxpool_params = (volatile maxpool2d_fp16_spatz_params_t *) params;
    out_hw_len = maxpool_params->h_out * maxpool_params->w_out;

    kdma_out((uintptr_t) (Y + (uintptr_t) maxpool_params->c_start * out_hw_len),
             maxpool_params->shard_Y,
             maxpool_params->c_len * out_hw_len * sizeof(float16));

    return 0;
}

/*
 * MaxPool of NCHW planes on this tile's Spatz, for operands that are already in this tile's L1: no
 * sharding across tiles, no L1 allocation and no L2 transfers.
 */
void MAGIA_maxpool2d_fp16_spatz_l1(const float16 *X,
                                   float16 *Y,
                                   uint32_t kernel_h,
                                   uint32_t kernel_w,
                                   uint32_t stride_h,
                                   uint32_t stride_w,
                                   uint32_t pad_h,
                                   uint32_t pad_w,
                                   uint32_t input_shape[4],
                                   uint32_t output_shape[4])
{
    volatile maxpool2d_fp16_spatz_params_t params = {
        .shard_X  = (uintptr_t)X,
        .shard_Y  = (uintptr_t)Y,
        .c_start  = 0,
        .c_len    = input_shape[0] * input_shape[1],
        .h_in     = input_shape[2],
        .w_in     = input_shape[3],
        .h_out    = output_shape[2],
        .w_out    = output_shape[3],
        .kernel_h = kernel_h,
        .kernel_w = kernel_w,
        .stride_h = stride_h,
        .stride_w = stride_w,
        .pad_h    = pad_h,
        .pad_w    = pad_w,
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

void MAGIA_maxpool2d_fp16_spatz(const float16* X, float16 *Y, uint32_t kernel_h, uint32_t kernel_w, uint32_t stride_h, uint32_t stride_w, uint32_t pad_h, uint32_t pad_w, uint32_t input_shape[4], uint32_t output_shape[4])
{
    int ret;
    volatile maxpool2d_fp16_spatz_params_t *params;


    PROF_PHASE(prof_cyc_alloc, ret, alloc_l1(&params, input_shape, output_shape));
    if (ret != 0) {
        printf("[CV32 (%d)] [%s] L1 allocation failed with error: %d\n", HID, KERNEL_NAME, ret);
        return;
    }

    PROF_PHASE(prof_cyc_data_in, ret, init_input_params((void *)params, X, kernel_h, kernel_w, stride_h, stride_w, pad_h, pad_w));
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
