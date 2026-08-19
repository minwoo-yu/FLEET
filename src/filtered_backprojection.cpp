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

    // 1. Filter projections (on GPU)
    filterProjections(g, NULL, params);

    // 2. Perform Weighted Backprojection
    bool ret = proj.backproject(g, f, params);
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