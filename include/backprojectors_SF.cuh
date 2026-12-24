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

#ifndef __BACKPROJECTORS_SF_H
#define __BACKPROJECTORS_SF_H

#include "cuda_runtime.h"
#include "parameters.h"

/**
 * Launches the separable footprint backprojection kernel for a single view chunk.
 */
bool launchBackproject_SF(cudaTextureObject_t g_txt, const int4& N_g_chunk, const float4& T_g, const float4& startVal_g,
                          float* f, const int4& N_f, const float4& T_f, const float4& startVal_f,
                          const parameters* params, float rFOVsq, const float2* dev_phis_trig, bool doWeight = false,
                          bool accum = false);

#endif
