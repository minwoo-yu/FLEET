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
// cuda module for the voxel-driven backprojection (Simplfied GPU-only)
////////////////////////////////////////////////////////////////////////////////

#ifndef __BACKPROJECTORS_VD_H
#define __BACKPROJECTORS_VD_H

#include "cuda_runtime.h"
#include "parameters.h"

/**
 * Launches the voxel-driven backprojection kernel for the active geometry.
 */
bool launchBackproject_VD(const float* g, const int4& N_g, const float4& T_g, const float4& startVal_g, float* f,
                          const int4& N_f, const float4& T_f, const float4& startVal_f, const parameters* params,
                          float rFOVsq, const float2* dev_phis_trig, bool doWeight = false);

#endif
