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
// c++ routines for some CPU-based computations
////////////////////////////////////////////////////////////////////////////////
#include "../include/cpu_utils.h"

#include <math.h>

int optimalFFTsize(int N) {
    // returns smallest number = 2^(n+1)*3^m such that 2^(n+1)*3^m >= N and n,m >= 0
    if (N <= 2) return 2;

    double c1 = log2(double(N) / 2.0) / log2(3);
    double c2 = 1.0 / log2(3);
    // 2^x*3^y = N ==> y = c1-c2*x
    double xbar = log2(double(N) / 2.0);
    int x, y;
    int minValue = int(pow(2, int(ceil(xbar)) + 1));
    int newValue;
    for (x = 0; x < int(ceil(xbar)); x++) {
        y = int(ceil(c1 - c2 * double(x)));
        newValue = int(pow(2, x + 1) * pow(3, y));
        if (newValue < minValue && y >= 0) minValue = newValue;
    }
    return minValue;
}

