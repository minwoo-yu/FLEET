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
// Projector class c++ header
////////////////////////////////////////////////////////////////////////////////
#ifndef __PROJECTORS_H
#define __PROJECTORS_H

#include "parameters.h"

/**
 * projectors class
 * This class handles tomographic projection and backprojection.
 * All functions assume data is on a GPU (device 0).
 */
class projectors {
   public:
    projectors();
    ~projectors();

    bool project(float* g, float* f, parameters* params);
    bool backproject(float* g, float* f, parameters* params, bool doWeight = false);
    bool weightedBackproject(float* g, float* f, parameters* params);
};

#endif
