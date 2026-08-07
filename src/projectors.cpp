////////////////////////////////////////////////////////////////////////////////
// Copyright 2022-2023 Lawrence Livermore National Security, LLC and other
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// -----------------------------------------------------------------------------
// Modified by Faster LivermorE Engine for computed Tomography (FLEET) Project
// Yonsei University, Seoul, Republic of Korea
// Contributed by Minwoo Yu (2026)
//
// Projector class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include "../include/projectors.h"

#include <stdio.h>
#include <stdlib.h>

#include "../include/backprojectors_SF.cuh"
#include "../include/backprojectors_VD.cuh"

projectors::projectors() {}
projectors::~projectors() {}

// Forward projection : TBD

bool projectors::backproject(float* g, float* f, parameters* params) {
    if (params == NULL || params->allDefined() == false || g == NULL || f == NULL) return false;
    if (params->engineType == parameters::VD)
        return backproject_VD(g, f, params);
    else
        return backproject_SF(g, f, params);
}

bool projectors::weightedBackproject(float* g, float* f, parameters* params) {
    if (params == NULL) return false;
    bool doExtrapolation_save = params->doExtrapolation;
    params->doExtrapolation = true;

    bool retVal = backproject(g, f, params);

    params->doExtrapolation = doExtrapolation_save;
    return retVal;
}
