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
// Unified host-side CUDA operator drivers for forward and backprojection
////////////////////////////////////////////////////////////////////////////////
#ifndef __OPERATORS_CUH
#define __OPERATORS_CUH

#include "parameters.h"

/**
 * These functions assume projection (g) and volume (f) are already on GPU.
 */
bool project_operator(float* g, float* f, parameters* params, bool accum = false);
bool backproject_operator(float* g, float* f, parameters* params, bool doWeight = false, bool accum = false);

#endif
