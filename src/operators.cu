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
// Unified host-side CUDA operator drivers for forward and backprojection
////////////////////////////////////////////////////////////////////////////////

#include <c10/cuda/CUDACachingAllocator.h>
#include <stdio.h>

#include "../include/backprojectors_SF.cuh"
#include "../include/backprojectors_VD.cuh"
#include "../include/cuda_utils.cuh"
#include "../include/operators.cuh"
#include "../include/projectors_SF.cuh"
#include "../include/ray_weighting.cuh"
#include "cuda_runtime.h"

/**
 * Forward projection host operator
 * Shapes:
 * - g: [numAngles, numRows, numCols] View x Detector Row x Detector Column
 * - f: [numZ, numY, numX] Volume z x Volume y x Volume x
 * - params: CT geometry and volume parameters
 * - doWeight: FBP weighted adjoint (B_w^T) if true, unweighted forward projection (A) if false
 **/
bool project_operator(float* g, float* f, parameters* params, bool doWeight) {
    if (g == NULL || f == NULL || params == NULL || params->allDefined() == false) return false;

    int4 N_f;
    float4 T_f;
    float4 startVal_f;
    setVolumeParams(params, N_f, T_f, startVal_f);

    int4 N_g;
    float4 T_g;
    float4 startVal_g;
    setProjectionParams(params, N_g, T_g, startVal_g, true);

    float2* dev_phis_trig = get_phis_trig(params->phis, N_g.x);
    const float rFOV = params->rFOV();
    const float rFOVsq = rFOV * rFOV;

    bool valid =
        launchProject_SF(g, f, N_g, T_g, startVal_g, N_f, T_f, startVal_f, params, rFOVsq, dev_phis_trig, doWeight);
    if (valid && doWeight && needsBackprojRayWeights(params)) {
        valid = applyBackprojRayWeights(g, g, params, true);
    }

    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "project_operator kernel failed: %s\n", cudaGetErrorString(cudaStatus));
        valid = false;
    }

    c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);
    return valid;
}

/**
 * Backprojection host operator
 * Shapes:
 * - g: [numAngles, numRows, numCols] View x Detector Row x Detector Column
 * - f: [numZ, numY, numX] Volume z x Volume y x Volume x
 * - params: CT geometry and volume parameters
 * - doWeight: FBP weighted backprojection if true, unweighted adjoint (A^T) if false
 **/
bool backproject_operator(float* g, float* f, parameters* params, bool doWeight) {
    if (g == NULL || f == NULL || params == NULL || params->allDefined() == false) return false;

    int4 N_f;
    float4 T_f;
    float4 startVal_f;
    setVolumeParams(params, N_f, T_f, startVal_f);

    int4 N_g;
    float4 T_g;
    float4 startVal_g;
    setProjectionParams(params, N_g, T_g, startVal_g, true);

    float* g_src = g;
    float* g_weighted = nullptr;
    if (!doWeight && needsBackprojRayWeights(params)) {
        g_weighted = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(params->projectionData_numberOfElements() *
                                                                        sizeof(float));
        if (!applyBackprojRayWeights(g_weighted, g, params)) {
            c10::cuda::CUDACachingAllocator::raw_delete(g_weighted);
            return false;
        }
        g_src = g_weighted;
    }

    float2* dev_phis_trig = get_phis_trig(params->phis, N_g.x);
    const float rFOV = params->rFOV();
    const float rFOVsq = rFOV * rFOV;

    bool valid = (params->engineType == parameters::VD)
                     ? launchBackproject_VD(g_src, N_g, T_g, startVal_g, f, N_f, T_f, startVal_f, params, rFOVsq,
                                            dev_phis_trig, doWeight)
                     : launchBackproject_SF(g_src, N_g, T_g, startVal_g, f, N_f, T_f, startVal_f, params, rFOVsq,
                                            dev_phis_trig, doWeight);

    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "backproject_operator kernel failed: %s\n", cudaGetErrorString(cudaStatus));
        valid = false;
    }

    if (g_weighted) c10::cuda::CUDACachingAllocator::raw_delete(g_weighted);
    c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);

    return valid;
}
