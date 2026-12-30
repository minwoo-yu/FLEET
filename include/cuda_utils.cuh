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
// basic CUDA operations
////////////////////////////////////////////////////////////////////////////////
#ifndef __CUDA_UTILS_H
#define __CUDA_UTILS_H
#pragma once
#include "parameters.h"
#define PHIS_TILE 128

#include "cuda_runtime.h"

// Wrapper to get trig array
float2* get_phis_trig(const float* dev_phis, int numAngles);

extern dim3 setBlockSize(int3 N);
extern dim3 setGridSize(int3 N, dim3 dimBlock);
extern dim3 setGridSize(int4 N, dim3 dimBlock);

bool setProjectionParams(parameters*, int4&, float4&, float4&, bool doNormalize = false);
bool setVolumeParams(parameters*, int4&, float4&, float4&);

#ifdef __CUDACC__
#include <type_traits>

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

template <typename Fn>
inline void dispatch_bool3(bool b1, bool b2, bool b3, Fn&& fn) {
    auto d3 = [&](auto t1, auto t2) {
        if (b3)
            fn(t1, t2, std::true_type{});
        else
            fn(t1, t2, std::false_type{});
    };
    auto d2 = [&](auto t1) {
        if (b2)
            d3(t1, std::true_type{});
        else
            d3(t1, std::false_type{});
    };
    if (b1)
        d2(std::true_type{});
    else
        d2(std::false_type{});
}

/**
 * Zero out NUM_S z-slices for voxels outside the FOV
 * Shapes:
 * - f_ptr:  Starting voxel pointer at slice k
 * - stride: Elements per z-slice (N_f.y * N_f.x)
 **/
__device__ __forceinline__ void clear_slices(float* f_ptr, uint64 stride) {
#pragma unroll
    for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
        *f_ptr = 0.0f;
        f_ptr += stride;
    }
}

/**
 * Write scaled slice values into output volume f
 * Shapes:
 * - f_ptr:  Starting voxel pointer at slice k
 * - stride: Elements per z-slice (N_f.y * N_f.x)
 * - vals:   [NUM_S] Accumulated values per thread
 * - scale:  Scalar multiplier applied before store
 **/
__device__ __forceinline__ void store_slices(float* f_ptr, uint64 stride, const float vals[NUM_S], float scale) {
#pragma unroll
    for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
        *f_ptr = vals[k_offset] * scale;
        f_ptr += stride;
    }
}

/**
 * Read a single pixel via read-only cache (__ldg) with boundary padding
 * Shapes:
 * - row_ptr: [Ncols] Pointer to one contiguous row
 * - col: Column index to load
 * - doExtrapolation: Clamp to [0, Ncols-1] if true, zero-pad if false
 **/
template <bool doExtrapolation>
__device__ __forceinline__ float load_g_pixel(const float* __restrict__ row_ptr, int col, int Ncols) {
    if constexpr (doExtrapolation) {
        return __ldg(row_ptr + min(max(col, 0), Ncols - 1));
    } else {
        return (col >= 0 && col < Ncols) ? __ldg(row_ptr + col) : 0.0f;
    }
}

/**
 * Linear interpolation of two neighboring pixels using precomputed column bounds (VD)
 * Shapes:
 * - row_ptr:            [Ncols] Pointer to one detector row
 * - c0, c1:             Column indices (pre-clamped when doExtrapolation is true)
 * - valid_c0, valid_c1: In-bounds ([0, Ncols - 1]) flags (used only when doExtrapolation is false)
 * - alpha:              Interpolation fraction in [0, 1) -> (1 - alpha)*v0 + alpha*v1
 **/
template <bool doExtrapolation>
__device__ __forceinline__ float load_g_2tap_pre(const float* __restrict__ row_ptr, int c0, int c1, bool valid_c0,
                                                 bool valid_c1, float alpha) {
    if constexpr (doExtrapolation) {  // replicate padding
        const float v0 = __ldg(row_ptr + c0);
        const float v1 = __ldg(row_ptr + c1);
        return fmaf(alpha, v1 - v0, v0);
    } else {  // zero padding
        const float v0 = valid_c0 ? __ldg(row_ptr + c0) : 0.0f;
        const float v1 = valid_c1 ? __ldg(row_ptr + c1) : 0.0f;
        return fmaf(alpha, v1 - v0, v0);
    }
}

/**
 * 3-tap weighted sum using precomputed column bounds (hoisted once per view for CBCT)
 * Shapes:
 * - row_ptr:            [Ncols] Pointer to one detector row
 * - c0, c1, c2:         Column indices (pre-clamped when doExtrapolation is true)
 * - valid_c0..valid_c2: In-bounds ([0, Ncols - 1]) flags (used only when doExtrapolation is false)
 * - hw0..hw2:           Horizontal footprint weights -> hw0*v0 + hw1*v1 + hw2*v2
 **/
template <bool doExtrapolation>
__device__ __forceinline__ float load_g_3tap_pre(const float* __restrict__ row_ptr, int c0, int c1, int c2,
                                                 bool valid_c0, bool valid_c1, bool valid_c2, float hw0, float hw1,
                                                 float hw2) {
    if constexpr (doExtrapolation) {  // replicate padding
        const float v0 = __ldg(row_ptr + c0);
        const float v1 = __ldg(row_ptr + c1);
        const float v2 = __ldg(row_ptr + c2);
        return fmaf(hw0, v0, fmaf(hw1, v1, hw2 * v2));
    } else {  // zero padding
        const float v0 = valid_c0 ? __ldg(row_ptr + c0) : 0.0f;
        const float v1 = valid_c1 ? __ldg(row_ptr + c1) : 0.0f;
        const float v2 = valid_c2 ? __ldg(row_ptr + c2) : 0.0f;
        return fmaf(hw0, v0, fmaf(hw1, v1, hw2 * v2));
    }
}

/**
 * 3-tap weighted sum for contiguous elements [idx0, idx0+1, idx0+2] with bounds check
 * Shapes:
 * - row_ptr:  [Ncols] Pointer to one contiguous row (g in BP, f or f_T in FP)
 * - idx0:     Starting index
 * - hw0..hw2: Weights -> hw0*v0 + hw1*v1 + hw2*v2
 * - doExtrapolation: Clamp to [0, Ncols-1] if true, zero-pad if false
 **/
template <bool doExtrapolation>
__device__ __forceinline__ float load_g_3tap(const float* __restrict__ row_ptr, int idx0, int Ncols, float hw0,
                                             float hw1, float hw2) {
    const float v0 = load_g_pixel<doExtrapolation>(row_ptr, idx0, Ncols);
    const float v1 = load_g_pixel<doExtrapolation>(row_ptr, idx0 + 1, Ncols);
    const float v2 = load_g_pixel<doExtrapolation>(row_ptr, idx0 + 2, Ncols);
    return fmaf(hw0, v0, fmaf(hw1, v1, hw2 * v2));
}

#endif

#endif
