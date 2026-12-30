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
// cuda header for GPU-based ramp and Hilbert filters
////////////////////////////////////////////////////////////////////////////////
#ifndef __RAMP_FILTER_H
#define __RAMP_FILTER_H

#include <vector>

#include "fleet_defines.h"
#include "parameters.h"

/**
 * This header and associated source file provide CUDA-based implementations of functions to apply
 * Hilbert and ramp filters to the projection data and 2D ramp filter applied to the z-slices of a volume.
 */

#include <cufft.h>
// cufftComplex* HilbertTransformFrequencyResponse(int N, parameters* params, float scalar = 1.0, float sampleShift = 0.0);
float* rampFilterFrequencyResponseMagnitude(int N, parameters* params, float scalar = 1.0);

std::vector<float> rampImpulseResponse_modified(int N, parameters* params);

bool conv1D(float*& g, parameters* params, float scalar = 1.0, int which = 0, float sampleShift = 0.0);
// bool Hilbert1D(float*& g, parameters* params, float scalar = 1.0, float sampleShift = 0.0);
bool rampFilter1D(float*& g, parameters* params, float scalar = 1.0);

int zeroPadForOffsetScanCols(parameters* params, bool& padOnLeft);
float* zeroPadForOffsetScan_GPU(const float* g, parameters* params, int& N_add, bool& padOnLeft);
float* allocOffsetScanPad_GPU(parameters* params, int& N_add, bool& padOnLeft);
void cropFromOffsetScan_GPU(float* g_out, const float* g_pad, parameters* params, int N_add, bool padOnLeft);
void freeOffsetScanPad(float* g_pad);

#endif
