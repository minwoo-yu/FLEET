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
// c++ header for some CPU-based computations
////////////////////////////////////////////////////////////////////////////////

#ifndef __CPU_UTILS_H
#define __CPU_UTILS_H

#include "parameters.h"

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif

struct FastDivmod {
    unsigned int d_;
    unsigned int magic_;
    unsigned int shift_;

    __host__ __device__ FastDivmod(unsigned int d = 1) : d_(d) {
        if (d == 0) d = 1;
        shift_ = 0;
        while ((1U << shift_) < d) shift_++;
        uint64 magic = ((1ULL << 32) * ((1ULL << shift_) - d)) / d + 1;
        magic_ = (unsigned int)magic;
    }

    __device__ __forceinline__ void divmod(unsigned int n, unsigned int& q, unsigned int& r) const {
#ifdef __CUDA_ARCH__
        unsigned int t = __umulhi(n, magic_);
#else
        unsigned int t = (unsigned int)(((uint64)n * magic_) >> 32);
#endif
        q = (t + n) >> shift_;
        r = n - q * d_;
    }
};

/**
 * Generic CPU-based utility functions
 */

int optimalFFTsize(int N);

#endif

