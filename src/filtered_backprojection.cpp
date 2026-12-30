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

#include "../include/operators.cuh"
#include "../include/ramp_filter.cuh"
#include "../include/ray_weighting.cuh"

// bool filteredBackprojection::HilbertFilterProjections(float* g, parameters* params, float scalar, float sampleShift) {
//     return convolve1D(g, params, scalar, 1, sampleShift);
// }

bool filteredBackprojection::rampFilterProjections(float* g, parameters* params, float scalar) {
    return convolve1D(g, params, scalar, 0);
}

bool filteredBackprojection::convolve1D(float* g, parameters* params, float scalar, int whichFilter,
                                        float sampleShift) {
    if (whichFilter == 0)
        return rampFilter1D(g, params, scalar);
    // else
    //     return Hilbert1D(g, params, scalar, sampleShift);
    return false;
}

bool filteredBackprojection::filterProjections(float* g, parameters* params, bool adjoint) {
    // Forward: R(W(g)); Adjoint: (R * W)^T = W^T * R^T = W(R(g))
    if (!adjoint) {
        applyPreRampFilterWeights(g, params);
        return rampFilterProjections(g, params, FBPscalar(params));
    }
    bool valid = rampFilterProjections(g, params, FBPscalar(params));
    if (valid) applyPreRampFilterWeights(g, params);
    return valid;
}

bool filteredBackprojection::execute(float* g, float* f, parameters* params) {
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
    if (ret) ret = backproject_operator(g_work, f, params, true);

    if (g_pad != NULL) {
        params->numCols = numCols_save;
        params->centerCol = centerCol_save;
        params->offsetScan = offsetScan_save;
        freeOffsetScanPad(g_pad);
    }
    return ret;
}

bool filteredBackprojection::executeAdjoint(float* g_out, float* f_grad, parameters* params) {
    // Adjoint of (B_w * R * P_off * W) = W^T * P_off^T * R^T * B_w^T
    int N_add = 0;
    bool padOnLeft = false;
    float* g_pad = allocOffsetScanPad_GPU(params, N_add, padOnLeft);
    float* g_work = (g_pad != NULL) ? g_pad : g_out;

    const int numCols_save = params->numCols;
    const float centerCol_save = params->centerCol;
    const bool offsetScan_save = params->offsetScan;
    if (g_pad != NULL) {
        params->numCols += N_add;
        if (padOnLeft) params->centerCol += float(N_add);
        params->offsetScan = false;
    }

    // 1. Adjoint of weightedBackproject: weighted project (includes inverse backproj ray weights)
    bool ret = project_operator(g_work, f_grad, params, true);

    // 2. Adjoint of ramp filter (self-adjoint R^T = R)
    if (ret) ret = rampFilterProjections(g_work, params, FBPscalar(params));

    // 3. Adjoint of offset-scan zero-padding (crop back to unpadded detector)
    if (g_pad != NULL) {
        params->numCols = numCols_save;
        params->centerCol = centerCol_save;
        params->offsetScan = offsetScan_save;
        if (ret) cropFromOffsetScan_GPU(g_out, g_pad, params, N_add, padOnLeft);
        freeOffsetScanPad(g_pad);
    }

    // 4. Adjoint of pre-ramp weights (diagonal W^T = W)
    if (ret) applyPreRampFilterWeights(g_out, params);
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