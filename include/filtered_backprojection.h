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
// Class for performing analytic inversion, i.e., Filtered Backprojection (FBP)
// algorithms.
////////////////////////////////////////////////////////////////////////////////
#ifndef __FILTERED_BACKPROJECTION_H
#define __FILTERED_BACKPROJECTION_H

#include <stdlib.h>

#include "parameters.h"

/**
 *  filteredBackprojection class
 * This class is responsible for all the logic required for analytic reconstruction, e.g., Filtered Backprojection
 * (FBP), of a particular geometry. This class assumes that calculations are performed only on a single GPU (Device 0).
 * All input and output data must reside on the GPU.
 */

class filteredBackprojection {
   public:
    // filteredBackprojection();
    // ~filteredBackprojection();

    // bool HilbertFilterProjections(float* g, parameters* params, float scalar, float sampleShift = 0.0);
    bool rampFilterProjections(float* g, parameters* params, float scalar);
    bool filterProjections(float* g, parameters* ctParams, bool adjoint = false);

    bool execute(float* g, float* f, parameters* params);
    bool executeAdjoint(float* g_out, float* f_grad, parameters* params);

   private:
    bool convolve1D(float* g, parameters* params, float scalar, int whichFilter, float sampleShift = 0.0);
    float FBPscalar(parameters* params);
};

#endif
