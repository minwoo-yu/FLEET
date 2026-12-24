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
// cuda header for ray weighting
////////////////////////////////////////////////////////////////////////////////
#ifndef __RAY_WEIGHTING_CUH
#define __RAY_WEIGHTING_CUH

#ifdef WIN32
#pragma once
#endif

#include <stdlib.h>

#include "parameters.h"

/**
 * This header and associated source file provide CUDA-based implementations of functions to calculate
 * the ray weighting steps of various FBP algorithms.
 */

bool applyPreRampFilterWeights(float* g, parameters* params);
// bool applyPostRampFilterWeights(float* g, parameters* params);
bool applyViewDependentPolarWeights(float* g, parameters* params, float* w, bool doInverse);

/**
 * Returns true if unweighted / adjoint backprojection requires detector-domain
 * ray weighting D_{u,v} for the given geometry, detectorType, and engineType.
 */
bool needsBackprojRayWeights(const parameters* params);

/**
 * Applies detector-domain adjoint ray weights D_{u,v} (or 1 / D_{u,v} when doInverse=true)
 * to projection data g_in and writes to g_out (supports both in-place g_out == g_in
 * and out-of-place g_out != g_in).
 */
bool applyBackprojRayWeights(float* g_out, const float* g_in, parameters* params, bool doInverse = false);

#endif
