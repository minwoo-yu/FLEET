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
#include <c10/cuda/CUDACachingAllocator.h>
#include <stdio.h>

#include "../include/cuda_utils.cuh"

/**
 * Precompute (sin, cos) lookup table for view angles (zero-padded to PHIS_TILE)
 * Shapes:
 * - phis: [numAngles] View angles in radians
 * - phis_trig: [numAnglesPadded] Packed (sin_phi, cos_phi) pairs
 * - numAngles: Actual number of projection views
 * - numAnglesPadded: View count rounded up to a multiple of PHIS_TILE
 **/
__global__ void computeTrigKernel(const float* phis, float2* phis_trig, int numAngles, int numAnglesPadded) {
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l < numAnglesPadded) {
        if (l < numAngles) {
            float s, c;
            __sincosf(phis[l], &s, &c);
            phis_trig[l] = make_float2(s, c);
        } else {
            phis_trig[l] = make_float2(0.0f, 1.0f);
        }
    }
}

/**
 * Allocate and populate device (sin, cos) lookup table via CUDACachingAllocator
 * Shapes:
 * - dev_phis: [numAngles] Device view angles in radians
 * - numAngles: Number of projection views
 * - return: [numAnglesPadded] Device float2 array of (sin_phi, cos_phi)
 **/
float2* get_phis_trig(const float* dev_phis, int numAngles) {
    int numAnglesPadded = ((numAngles + PHIS_TILE - 1) / PHIS_TILE) * PHIS_TILE;
    float2* dev_phis_trig = (float2*)c10::cuda::CUDACachingAllocator::raw_alloc(numAnglesPadded * sizeof(float2));
    computeTrigKernel<<<(numAnglesPadded + 255) / 256, 256>>>(dev_phis, dev_phis_trig, numAngles, numAnglesPadded);
    return dev_phis_trig;
}

/**
 * Choose a default 3D thread block size for the given grid dimensions
 * Shapes:
 * - N: [N.x, N.y, N.z] Problem size along x, y, z
 * - return: (8, 8, 8), flattened to 16x16 along the two larger axes if any dim < 8
 **/
dim3 setBlockSize(int3 N) {
    dim3 dimBlock(8, 8, 8);
    if (N.z < 8) {
        dimBlock.x = 16;
        dimBlock.y = 16;
        dimBlock.z = 1;
    } else if (N.y < 8) {
        dimBlock.x = 16;
        dimBlock.y = 1;
        dimBlock.z = 16;
    } else if (N.x < 8) {
        dimBlock.x = 1;
        dimBlock.y = 16;
        dimBlock.z = 16;
    }
    return dimBlock;
}

/**
 * Compute ceiling-rounded 3D CUDA grid dimensions for a given problem and block size
 * Shapes:
 * - N: [N.x, N.y, N.z] Problem size along x, y, z
 * - dimBlock: Thread block dimensions
 **/
dim3 setGridSize(int3 N, dim3 dimBlock) {
    dim3 dimGrid(int(ceil(double(N.x) / double(dimBlock.x))), int(ceil(double(N.y) / double(dimBlock.y))),
                 int(ceil(double(N.z) / double(dimBlock.z))));
    return dimGrid;
}

dim3 setGridSize(int4 N, dim3 dimBlock) { return setGridSize(make_int3(N.x, N.y, N.z), dimBlock); }

/**
 * Pack projection geometry parameters into int4/float4 structs for kernels
 * Shapes:
 * - N:         [numAngles, numRows, numCols, numAngles] Projection dims
 * - T:         [T_phi, pixelHeight, pixelWidth, helicalPitch] Sampling intervals
 * - startVals: [phi_0, v_0, u_0, z_source_offset] Starting coordinates
 * - doNormalize: Scale u (and v for CONE) by 1/sdd; curved u is converted to radians via atanf
 **/
bool setProjectionParams(parameters* params, int4& N, float4& T, float4& startVals, bool doNormalize) {
    if (params == NULL) return false;
    N.x = params->numAngles;
    N.y = params->numRows;
    N.z = params->numCols;
    N.w = params->numAngles;
    T.x = (float)params->T_phi();
    T.y = params->pixelHeight;
    T.z = params->pixelWidth;
    T.w = (params->geometry == parameters::CONE) ? params->helicalPitch : 0.0f;
    startVals.x = (float)params->phi_0();
    startVals.y = (float)params->v_0();
    startVals.z = (float)params->u_0();
    startVals.w = (params->geometry == parameters::CONE) ? params->z_source_offset : 0.0f;

    if (params->detectorType == parameters::CURVED) {
        T.z = atanf(T.z / params->sdd);
    } else if (doNormalize && params->geometry != parameters::PARALLEL) {
        T.z /= params->sdd;
        startVals.z /= params->sdd;
    }
    if (doNormalize && params->geometry == parameters::CONE) {
        T.y /= params->sdd;
        startVals.y /= params->sdd;
    }
    return true;
}

/**
 * Pack volume geometry parameters into int4/float4 structs for kernels
 * Shapes:
 * - N:         [numX, numY, numZ, -] Volume dimensions
 * - T:         [voxelWidth, voxelWidth, voxelHeight, -] Voxel intervals
 * - startVals: [x_0, y_0, z_0, -] Starting coordinates of voxel (0, 0, 0)
 **/
bool setVolumeParams(parameters* params, int4& N, float4& T, float4& startVals) {
    if (params == NULL) return false;
    N.x = params->numX;
    N.y = params->numY;
    N.z = params->numZ;
    T.x = params->voxelWidth;
    T.y = params->voxelWidth;
    T.z = params->voxelHeight;
    startVals.x = (float)params->x_0();
    startVals.y = (float)params->y_0();
    startVals.z = (float)params->z_0();
    return true;
}