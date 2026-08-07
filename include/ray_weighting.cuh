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

#endif
