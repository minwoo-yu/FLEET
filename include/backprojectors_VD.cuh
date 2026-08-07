////////////////////////////////////////////////////////////////////////////////
// Copyright 2023-2024 Kyle Champley
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// -----------------------------------------------------------------------------
// Modified by Faster LivermorE Engine for computed Tomography (FLEET) Project
// Yonsei University, Seoul, Republic of Korea
// Contributed by Minwoo Yu (2026)
//
// cuda module for the voxel-driven backprojection (Simplfied GPU-only)
////////////////////////////////////////////////////////////////////////////////

#ifndef __BACKPROJECTORS_VD_H
#define __BACKPROJECTORS_VD_H

#include "parameters.h"

/**
 * These functions assume projection (g) and volume (f) are already on GPU.
 */
bool backproject_VD(float* g, float* f, parameters* params);

#endif
