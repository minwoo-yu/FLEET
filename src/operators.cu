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

#include <algorithm>

#include "../include/backprojectors_SF.cuh"
#include "../include/backprojectors_VD.cuh"
#include "../include/cuda_utils.h"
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
 * - accum: Accumulate into g if true, overwrite if false
 **/
bool project_operator(float* g, float* f, parameters* params, bool accum) {
    if (g == NULL || f == NULL || params == NULL || params->allDefined() == false) return false;

    const bool isLayered = (params->geometry != parameters::CONE);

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

    // Get or Create Volume Texture using Cache
    // ponytail: cudaArrayLayered caps numZ <= 2048; upgrade path is z-chunking if numZ > 2048
    cudaTextureObject_t f_txt = 0;
    cudaArray* f_array = proj_texture_volume(N_f, isLayered, f_txt);
    if (f_txt == 0 || f_array == nullptr) {
        c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);
        return false;
    }

    // Copy volume data into cached texture array
    cudaMemcpy3DParms copyParams = {0};
    copyParams.extent = make_cudaExtent(N_f.x, N_f.y, N_f.z);
    copyParams.kind = cudaMemcpyDeviceToDevice;
    copyParams.srcPtr = make_cudaPitchedPtr(f, (size_t)N_f.x * sizeof(float), (size_t)N_f.x, (size_t)N_f.y);
    copyParams.dstArray = (cudaArray_t)f_array;
    cudaError_t copyStatus = cudaMemcpy3D(&copyParams);
    if (copyStatus != cudaSuccess) {
        fprintf(stderr, "project_operator cudaMemcpy3D failed: %s\n", cudaGetErrorString(copyStatus));
        c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);
        return false;
    }

    bool ok =
        launchProject_SF(g, N_g, T_g, startVal_g, f_txt, N_f, T_f, startVal_f, params, rFOVsq, dev_phis_trig, accum);

    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "project_operator kernel failed: %s\n", cudaGetErrorString(cudaStatus));
        ok = false;
    }

    c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);
    return ok;
}

/**
 * Backprojection host operator
 * Shapes:
 * - g: [numAngles, numRows, numCols] View x Detector Row x Detector Column
 * - f: [numZ, numY, numX] Volume z x Volume y x Volume x
 * - params: CT geometry and volume parameters
 * - doWeight: FBP weighted backprojection if true, unweighted adjoint (A^T) if false
 * - accum: Accumulate into f if true, overwrite if false
 **/
bool backproject_operator(float* g, float* f, parameters* params, bool doWeight, bool accum) {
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

    const int maxAnglesPerChunk = 2048;
    bool chunk_accum = accum;
    bool ok = true;

    for (int startAngle = 0; startAngle < N_g.x; startAngle += maxAnglesPerChunk) {
        int numAnglesThisChunk = std::min(N_g.x - startAngle, maxAnglesPerChunk);

        int4 N_g_chunk = N_g;
        N_g_chunk.x = numAnglesThisChunk;

        cudaTextureObject_t d_data_txt = 0;
        cudaArray* d_data_array = backproj_texture_chunk(N_g_chunk, params->doExtrapolation, d_data_txt);
        if (d_data_txt == 0 || d_data_array == nullptr) {
            ok = false;
            break;
        }

        cudaMemcpy3DParms copyParams = {0};
        copyParams.extent = make_cudaExtent(N_g_chunk.z, N_g_chunk.y, N_g_chunk.x);
        copyParams.kind = cudaMemcpyDeviceToDevice;
        copyParams.srcPtr =
            make_cudaPitchedPtr(g_src + uint64(startAngle) * uint64(N_g.y) * N_g.z, (size_t)N_g_chunk.z * sizeof(float),
                                (size_t)N_g_chunk.z, (size_t)N_g_chunk.y);
        copyParams.dstArray = (cudaArray_t)d_data_array;
        cudaError_t copyStatus = cudaMemcpy3D(&copyParams);
        if (copyStatus != cudaSuccess) {
            fprintf(stderr, "backproject_operator cudaMemcpy3D failed: %s\n", cudaGetErrorString(copyStatus));
            ok = false;
            break;
        }

        if (params->engineType == parameters::VD) {
            ok = launchBackproject_VD(d_data_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params, rFOVsq,
                                      dev_phis_trig + startAngle, doWeight, chunk_accum);
        } else {
            ok = launchBackproject_SF(d_data_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params, rFOVsq,
                                      dev_phis_trig + startAngle, doWeight, chunk_accum);
        }
        if (!ok) break;
        chunk_accum = true;
    }

    cudaError_t cudaStatus = cudaGetLastError();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "backproject_operator kernel failed: %s\n", cudaGetErrorString(cudaStatus));
        ok = false;
    }

    if (g_weighted) c10::cuda::CUDACachingAllocator::raw_delete(g_weighted);
    c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);

    return ok;
}
