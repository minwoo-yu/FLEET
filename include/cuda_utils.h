////////////////////////////////////////////////////////////////////////////////
// Copyright 2022-2023 Lawrence Livermore National Security, LLC and other
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// -----------------------------------------------------------------------------
// Modified by Faster LivermorE Engine for computed Tomography (FLEET) Project
// Contributed by Minwoo Yu (2026)
//
// basic CUDA operations
////////////////////////////////////////////////////////////////////////////////
#ifndef __CUDA_UTILS_H
#define __CUDA_UTILS_H
#pragma once
#include "parameters.h"
#define PHIS_TILE 128

#include "cuda_runtime.h"

// Wrapper to get trig array
float2* get_phis_trig(const float* dev_phis, int numAngles);

#define GPU_MEMORY_SAFETY_MULTIPLIER 0.9

extern dim3 setBlockSize(int3 N);
extern dim3 setGridSize(int3 N, dim3 dimBlock);
extern dim3 setBlockSize(int4 N);
extern dim3 setGridSize(int4 N, dim3 dimBlock);

bool setProjectionParams(parameters*, int4&, float4&, float4&, bool doNormalize = false);
bool setVolumeParams(parameters*, int4&, float4&, float4&);

struct TextureCacheEntry {
    cudaArray* d_array = nullptr;
    cudaTextureObject_t d_tex = 0;
    int4 N = {0, 0, 0, 0};
    bool useExtrapolation = false;

    void clear() {
        if (d_tex || d_array) cudaStreamSynchronize(0);
        if (d_tex) cudaDestroyTextureObject(d_tex);
        if (d_array) cudaFreeArray(d_array);
        d_tex = 0;
        d_array = nullptr;
    }
};

cudaArray* backproj_texture_chunk(const int4& N_g_chunk, bool doExtrapolation, cudaTextureObject_t& d_data_txt);
cudaArray* proj_texture_volume(const int4& N_f, bool isLayered, cudaTextureObject_t& d_data_txt);

#endif
