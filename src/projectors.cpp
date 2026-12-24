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
// Projector class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include "../include/projectors.h"

#include <stdio.h>
#include <stdlib.h>

#include "../include/operators.cuh"

projectors::projectors() {}
projectors::~projectors() {}

bool projectors::project(float* g, float* f, parameters* params) {
    if (params == NULL || params->allDefined() == false || g == NULL || f == NULL) return false;
    return project_operator(g, f, params);
}

bool projectors::backproject(float* g, float* f, parameters* params, bool doWeight) {
    if (params == NULL || params->allDefined() == false || g == NULL || f == NULL) return false;
    return backproject_operator(g, f, params, doWeight);
}

bool projectors::weightedBackproject(float* g, float* f, parameters* params) {
    if (params == NULL) return false;
    bool doExtrapolation_save = params->doExtrapolation;
    params->doExtrapolation = true;

    bool retVal = backproject(g, f, params, true);

    params->doExtrapolation = doExtrapolation_save;
    return retVal;
}
