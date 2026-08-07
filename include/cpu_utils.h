////////////////////////////////////////////////////////////////////////////////
// Copyright 2022-2023 Lawrence Livermore National Security, LLC and other
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// -----------------------------------------------------------------------------
// Modified by Faster LivermorE Engine for computed Tomography (FLEET) Project
// Yonsei University, Seoul, Republic of Korea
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
 * This header and associated source file are for generic CPU-based functions that are used in LEAP
 */

int optimalFFTsize(int N);
uint32 nextPowerOf2(uint32 n);
// double getAvailableGBofMemory();
// size_t getPhysicalMemorySize();

float* getSlice(float*, int, parameters*);
float* getProjection(float*, int, parameters*);

float tex3D(float* f, int, int, int, parameters* params);
float tex3D(float* f, float iz, float iy, float ix, parameters* params);
float tex3D_rev(float* f, float ix, float iy, float iz, parameters* params);
// bool transpose_ZYX_to_XYZ(float* f, parameters* params);

float innerProduct_cpu(float*, float*, int N_1, int N_2, int N_3);
bool equal_cpu(float*, float*, int N_1, int N_2, int N_3);
bool scale_cpu(float*, float, int N_1, int N_2, int N_3);
bool sub_cpu(float*, float*, int N_1, int N_2, int N_3);
bool scalarAdd_cpu(float*, float, float*, int N_1, int N_2, int N_3);
bool clip_cpu(float*, int N_1, int N_2, int N_3, float clipVal = 0.0);
bool replaceZeros_cpu(float*, int N_1, int N_2, int N_3, float newVal = 1.0);
float sum_cpu(float*, int N_1, int N_2, int N_3);

float* rotateAroundAxis(float* theAxis, float phi, float* aVec);

char swapEndian(char);
short swapEndian(short);
unsigned short swapEndian(unsigned short);
int swapEndian(int);
float swapEndian(float);
double swapEndian(double);
unsigned int swapEndian(unsigned int);

template <typename T>
T bswap(T val);

#include <assert.h>

#include <chrono>

using namespace std::chrono_literals;

template <class DT = std::chrono::milliseconds, class ClockT = std::chrono::steady_clock>
class Timer {
    using timep_t = decltype(ClockT::now());

    timep_t _start = ClockT::now();
    timep_t _end = {};

   public:
    void tick() {
        _end = timep_t{};
        _start = ClockT::now();
    }

    void tock() { _end = ClockT::now(); }

    template <class duration_t = DT>
    auto duration() const {
        // Use gsl_Expects if your project supports it.
        assert(_end != timep_t{} && "Timer must toc before reading the time");
        return std::chrono::duration_cast<duration_t>(_end - _start);
    }
};

#endif
