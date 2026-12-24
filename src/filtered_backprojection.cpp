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
// FBP class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include "../include/filtered_backprojection.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/projectors.h"
#include "../include/ramp_filter.cuh"
#include "../include/ray_weighting.cuh"

bool filteredBackprojection::HilbertFilterProjections(float* g, parameters* params, float scalar, float sampleShift) {
    return convolve1D(g, params, scalar, 1, sampleShift);
}

bool filteredBackprojection::rampFilterProjections(float* g, parameters* params, float scalar) {
    return convolve1D(g, params, scalar, 0);
}

bool filteredBackprojection::convolve1D(float* g, parameters* params, float scalar, int whichFilter,
                                        float sampleShift) {
    if (whichFilter == 0)
        return rampFilter1D(g, params, scalar);
    else
        return Hilbert1D(g, params, scalar, sampleShift);
}

bool filteredBackprojection::filterProjections(float* g, float* g_out, parameters* params) {
    // Pre-weighting, Ramp, Post-weighting
    // These functions assume everything is on GPU
    applyPreRampFilterWeights(g, params);
    return rampFilterProjections(g, params, FBPscalar(params));
    // return applyPostRampFilterWeights(g, params);
}

bool filteredBackprojection::execute(float* g, float* f, parameters* params) {
    projectors proj;

    // 1. Pre-weight on unpadded detector so offset-scan delta/cos² match the original edges
    applyPreRampFilterWeights(g, params);

    // 2. Zero-pad missing side for offset scan (without mutating caller's saved geometry)
    int N_add = 0;
    bool padOnLeft = false;
    float* g_pad = zeroPadForOffsetScan_GPU(g, params, N_add, padOnLeft);
    float* g_work = (g_pad != NULL) ? g_pad : g;

    const int numCols_save = params->numCols;
    const float centerCol_save = params->centerCol;
    const bool offsetScan_save = params->offsetScan;
    if (g_pad != NULL) {
        params->numCols += N_add;
        if (padOnLeft) params->centerCol += float(N_add);
        params->offsetScan = false;
    }

    // 3. Ramp filter + weighted backprojection
    bool ret = rampFilterProjections(g_work, params, FBPscalar(params));
    if (ret) ret = proj.weightedBackproject(g_work, f, params);

    if (g_pad != NULL) {
        params->numCols = numCols_save;
        params->centerCol = centerCol_save;
        params->offsetScan = offsetScan_save;
        freeOffsetScanPad(g_pad);
    }
    return ret;
}

float filteredBackprojection::FBPscalar(parameters* params) {
    float magFactor = params->sod / params->sdd;
    if (params->geometry == parameters::CONE)
        return 1.0f / (2.0f * PI) *
               fabs(params->T_phi() * params->pixelWidth * magFactor * params->pixelHeight * magFactor /
                    (params->voxelWidth * params->voxelWidth * params->voxelHeight));
    else if (params->geometry == parameters::FAN)
        return 1.0f / (2.0f * PI) *
               fabs(params->T_phi() * params->pixelWidth * magFactor * params->pixelHeight /
                    (params->voxelWidth * params->voxelWidth * params->voxelHeight));
    else
        return 1.0f / (2.0f * PI) *
               fabs(params->T_phi() * params->pixelWidth / (params->voxelWidth * params->voxelWidth));
}