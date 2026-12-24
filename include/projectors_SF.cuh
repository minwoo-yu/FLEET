////////////////////////////////////////////////////////////////////////////////
// Copyright 2023-2024 Kyle Champley
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// -----------------------------------------------------------------------------
// Modified by Faster LivermorE Engine for computed Tomography (FLEET) Project
// Contributed by Minwoo Yu (2026)
//
// cuda module for the separable footprint forward projection (Simplified GPU-only)
////////////////////////////////////////////////////////////////////////////////

#ifndef __PROJECTORS_SF_H
#define __PROJECTORS_SF_H

#include "cuda_runtime.h"
#include "parameters.h"

/**
 * Launches the separable footprint forward projection kernel for the active geometry.
 */
bool launchProject_SF(float* g, const int4& N_g, const float4& T_g, const float4& startVal_g, cudaTextureObject_t f_txt,
                      const int4& N_f, const float4& T_f, const float4& startVal_f, const parameters* params,
                      float rFOVsq, const float2* dev_phis_trig, bool accum = false);

#endif
