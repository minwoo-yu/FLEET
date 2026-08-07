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
// cuda module for the separable footprint backprojection
////////////////////////////////////////////////////////////////////////////////

#include <c10/cuda/CUDACachingAllocator.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../include/cuda_utils.h"
#include "cuda_runtime.h"

// Note that SF uses TMU twice as much as the voxel-driven method.
// This SF method is "accelerated method" from the original LEAP paper.
// If voxel size is too small or large, the performance will be degraded.
namespace backprojector_cache {
struct TextureCacheEntry {
    cudaArray* d_array = nullptr;
    cudaTextureObject_t d_tex = 0;
    int4 N = {0, 0, 0, 0};
    bool useExtrapolation = false;

    void clear() {
        if (d_tex) cudaDestroyTextureObject(d_tex);
        if (d_array) cudaFreeArray(d_array);
        d_tex = 0;
        d_array = nullptr;
    }
};
static std::unordered_map<std::string, TextureCacheEntry> cache;
static std::list<std::string> order;
static std::mutex mutex;
static const int MAX_CACHE_SIZE = 64;
}  // namespace backprojector_cache

/**
 * CBCT backprojection kernel (cylinderical curved detector)
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Pixel or Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 **/
template <bool accurately>
__global__ void curvedConeBeamBackprojectorKernel_SF(cudaTextureObject_t g, const int4 N_g, const float4 T_g,
                                                     const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                                     const float4 T_f, const float4 startVals_f, const float R,
                                                     const float D, const float tau, const float rFOVsq,
                                                     const float2* __restrict__ phis_trig, bool accum) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_SLICES_PER_THREAD;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * stride + uint64(j * N_f.x + i);

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    const float z = k * T_f.z + startVals_f.z;
    if (x * x + y * y > rFOVsq) {
        float* f_ptr = f + idx;
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = 0.0f;
            f_ptr += stride;
        }
        return;
    }

    const float T_x_over_2 = 0.5f * T_f.x;
    const float v0_over_Tv = __fdividef(startVals_g.y, T_g.y);
    const float Tz_over_Tv = __fdividef(T_f.z, T_g.y);
    const float Tv_inv = __fdividef(1.0f, T_g.y);
    const float Tu_inv = __fdividef(1.0f, T_g.z);
    const float Tu_inv_startZ = startVals_g.z * Tu_inv;

    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float v_phi_x_start_num = __fdividef(z, T_g.y);
#pragma unroll 2
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float sin_Tx = sin_phi * T_x_over_2;
        const float cos_Tx = cos_phi * T_x_over_2;

        float B_x = (sin_phi < 0.0f) ? -cos_Tx : cos_Tx;
        const float B_y = (cos_phi < 0.0f) ? sin_Tx : -sin_Tx;

        const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;
        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

        const float dist_from_source_components_x = fabsf(R * cos_phi + tau * sin_phi - x);
        const float dist_from_source_components_y = fabsf(R * sin_phi - tau * cos_phi - y);
        const float dist_from_source = sqrtf(dist_from_source_components_x * dist_from_source_components_x +
                                             dist_from_source_components_y * dist_from_source_components_y);
        const float bpWeight_l_phi =
            T_f.x * __fdividef(dist_from_source, fmaxf(dist_from_source_components_x, dist_from_source_components_y));
        const float u_arg = x_dot_theta_perp * R_minus_x_dot_theta_inv;
        const float x_denom = fabsf(u_arg * cos_phi - sin_phi);
        const float y_denom = fabsf(u_arg * sin_phi + cos_phi);
        float A_x;
        if (x_denom > y_denom)
            A_x = fabsf(sin_Tx);
        else {
            A_x = fabsf(cos_Tx);
            B_x = B_y;
        }

        const float tau_low =
            (atanf((x_dot_theta_perp - A_x) * __fdividef(1.0f, R_minus_x_dot_theta - B_x))) * Tu_inv - Tu_inv_startZ;
        const float tau_high =
            (atanf((x_dot_theta_perp + A_x) * __fdividef(1.0f, R_minus_x_dot_theta + B_x))) * Tu_inv - Tu_inv_startZ;

        float idx_first = floorf(tau_low + 0.5f);  // first detector index
        const float idx_last = idx_first + 2.5f;

        const float hw_0 = fminf(tau_high, idx_first + 1.5f) - tau_low;
        const float hw_1 = (tau_high - tau_low) - hw_0;

        idx_first = idx_first + 0.5f + __fdividef(fmaxf(0.0f, fminf(tau_high - idx_first - 0.5f, 1.0f)), hw_0);

        const float h_weight_0 = hw_0 * bpWeight_l_phi;
        const float h_weight_1 = hw_1 * bpWeight_l_phi;

        const float dist_from_source_inv = __fdividef(1.0f, dist_from_source);
        const float v_phi_x_step_A = Tz_over_Tv * dist_from_source_inv;
        const float v_hpi_x_step_half = 0.5f * v_phi_x_step_A;
        const float v_phi_x_first = v_phi_x_start_num * dist_from_source_inv - v0_over_Tv;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            const float v_phi_x = v_phi_x_first + k_offset * v_phi_x_step_A;
            const float row_high_A = floorf(v_phi_x - v_hpi_x_step_half + 0.5f) + 0.5f;
            const float row_higher_A = row_high_A + 2.0f;

            const float z_high_A = v_phi_x + v_hpi_x_step_half - row_high_A;
            const float v_weight_0 = fminf(v_phi_x_step_A, v_phi_x_step_A - z_high_A);
            const float v_weight_1 = fmaxf(0.0f, fminf(z_high_A, 1.0f));
            const float v_weight_norm = v_weight_1 / (v_weight_0 + v_weight_1);

            const float v_weight_main = accurately ? (v_weight_0 + v_weight_1) : v_phi_x_step_A;
            const float v_weight_acc = accurately ? fmaxf(0.0f, z_high_A - 1.0f) : 0.0f;

            vals[k_offset] += (tex2DLayered<float>(g, idx_first, row_high_A + v_weight_norm, l) * h_weight_0 +
                               tex2DLayered<float>(g, idx_last, row_high_A + v_weight_norm, l) * h_weight_1) *
                              v_weight_main;

            if (v_weight_acc > 0.0f) {
                vals[k_offset] += (tex2DLayered<float>(g, idx_first, row_higher_A, l) * h_weight_0 +
                                   tex2DLayered<float>(g, idx_last, row_higher_A, l) * h_weight_1) *
                                  v_weight_acc;
            }
        }
    }

    float* f_ptr = f + idx;
    if (accum) {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr += vals[k_offset];
            f_ptr += stride;
        }
    } else {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = vals[k_offset];
            f_ptr += stride;
        }
    }
}
/**
 * CBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Pixel or Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool accurately>
__global__ void coneBeamBackprojectorKernel_SF(cudaTextureObject_t g, const int4 N_g, const float4 T_g,
                                               const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                               const float4 T_f, const float4 startVals_f, const float R, const float D,
                                               const float tau, const float rFOVsq,
                                               const float2* __restrict__ phis_trig, bool accum) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_SLICES_PER_THREAD;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * stride + uint64(j * N_f.x + i);

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    const float z = k * T_f.z + startVals_f.z;
    if (x * x + y * y > rFOVsq) {
        float* f_ptr = f + idx;
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = 0.0f;
            f_ptr += stride;
        }
        return;
    }

    const float T_x_over_2 = 0.5f * T_f.x;
    const float v0_over_Tv = __fdividef(startVals_g.y, T_g.y);
    const float Tz_over_Tv = __fdividef(T_f.z, T_g.y);
    const float Tv_inv = __fdividef(1.0f, T_g.y);
    const float Tu_inv = __fdividef(1.0f, T_g.z);
    const float Tu_inv_startZ = startVals_g.z * Tu_inv;

    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float v_phi_x_start_num = __fdividef(z, T_g.y);
#pragma unroll 2
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float sin_Tx = sin_phi * T_x_over_2;
        const float cos_Tx = cos_phi * T_x_over_2;

        float B_x = (sin_phi < 0.0f) ? -cos_Tx : cos_Tx;
        const float B_y = (cos_phi < 0.0f) ? sin_Tx : -sin_Tx;

        const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;
        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

        const float u_arg = x_dot_theta_perp * R_minus_x_dot_theta_inv;
        const float x_denom = fabsf(u_arg * cos_phi - sin_phi);
        const float y_denom = fabsf(u_arg * sin_phi + cos_phi);
        const float bpWeight_l_phi = __fdividef(T_f.x, fmaxf(x_denom, y_denom));

        float A_x;
        if (x_denom > y_denom)
            A_x = fabsf(sin_Tx);
        else {
            A_x = fabsf(cos_Tx);
            B_x = B_y;
        }

        const float tau_low = (x_dot_theta_perp - A_x) * __fdividef(Tu_inv, R_minus_x_dot_theta - B_x) - Tu_inv_startZ;
        const float tau_high = (x_dot_theta_perp + A_x) * __fdividef(Tu_inv, R_minus_x_dot_theta + B_x) - Tu_inv_startZ;

        float idx_first = floorf(tau_low + 0.5f);  // first detector index
        const float idx_last = idx_first + 2.5f;

        const float hw_0 = fminf(tau_high, idx_first + 1.5f) - tau_low;
        const float hw_1 = tau_high - tau_low - hw_0;

        idx_first = idx_first + 0.5f + __fdividef(fmaxf(0.0f, fminf(tau_high - idx_first - 0.5f, 1.0f)), hw_0);

        const float h_weight_0 = hw_0 * bpWeight_l_phi;
        const float h_weight_1 = hw_1 * bpWeight_l_phi;

        const float v_phi_x_step_A = Tz_over_Tv * R_minus_x_dot_theta_inv;
        const float v_hpi_x_step_half = 0.5f * v_phi_x_step_A;
        const float v_phi_x_first = v_phi_x_start_num * R_minus_x_dot_theta_inv - v0_over_Tv;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            const float v_phi_x = v_phi_x_first + k_offset * v_phi_x_step_A;
            const float row_high_A = floorf(v_phi_x - v_hpi_x_step_half + 0.5f) + 0.5f;
            const float row_higher_A = row_high_A + 2.0f;

            const float z_high_A = v_phi_x + v_hpi_x_step_half - row_high_A;
            const float v_weight_0 = fminf(v_phi_x_step_A, v_phi_x_step_A - z_high_A);
            const float v_weight_1 = fmaxf(0.0f, fminf(z_high_A, 1.0f));
            const float v_weight_norm = v_weight_1 / (v_weight_0 + v_weight_1);

            const float v_weight_main = accurately ? (v_weight_0 + v_weight_1) : v_phi_x_step_A;
            const float v_weight_acc = accurately ? fmaxf(0.0f, z_high_A - 1.0f) : 0.0f;

            vals[k_offset] += (tex2DLayered<float>(g, idx_first, row_high_A + v_weight_norm, l) * h_weight_0 +
                               tex2DLayered<float>(g, idx_last, row_high_A + v_weight_norm, l) * h_weight_1) *
                              v_weight_main;

            if (v_weight_acc > 0.0f) {
                vals[k_offset] += (tex2DLayered<float>(g, idx_first, row_higher_A, l) * h_weight_0 +
                                   tex2DLayered<float>(g, idx_last, row_higher_A, l) * h_weight_1) *
                                  v_weight_acc;
            }
        }
    }
    float* f_ptr = f + idx;
    if (accum) {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr += vals[k_offset];
            f_ptr += stride;
        }
    } else {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = vals[k_offset];
            f_ptr += stride;
        }
    }
}

/**
 * FBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Pixel or Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
__global__ void fanBeamBackprojectorKernel_SF(cudaTextureObject_t g, int4 N_g, float4 T_g, float4 startVals_g,
                                              float* __restrict__ f, int4 N_f, float4 T_f, float4 startVals_f, float R,
                                              float D, float tau, const float rFOVsq,
                                              const float2* __restrict__ phis_trig, bool accum) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_SLICES_PER_THREAD;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * stride + uint64(j * N_f.x + i);

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    if (x * x + y * y > rFOVsq) {
        float* f_ptr = f + idx;
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = 0.0f;
            f_ptr += stride;
        }
        return;
    }

    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float iv = float(k) + 0.5f;
    const float T_x_over_2 = 0.5f * T_f.x;
    const float Tu_inv = __fdividef(1.0f, T_g.z);
    const float Tu_inv_startZ = startVals_g.z * Tu_inv;

#pragma unroll 2
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        float B_x = (sin_phi < 0.0f) ? -cos_phi * T_x_over_2 : cos_phi * T_x_over_2;
        const float B_y = (cos_phi < 0.0f) ? sin_phi * T_x_over_2 : -sin_phi * T_x_over_2;

        const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;
        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

        const float u_arg = x_dot_theta_perp * R_minus_x_dot_theta_inv;
        const float x_denom = fabsf(u_arg * cos_phi - sin_phi);
        const float y_denom = fabsf(u_arg * sin_phi + cos_phi);

        float A_x;
        if (x_denom > y_denom)
            A_x = fabsf(sin_phi) * T_x_over_2;
        else {
            A_x = fabsf(cos_phi) * T_x_over_2;
            B_x = B_y;
        }
        const float tau_low = (x_dot_theta_perp - A_x) * __fdividef(Tu_inv, R_minus_x_dot_theta - B_x) - Tu_inv_startZ;
        const float tau_high = (x_dot_theta_perp + A_x) * __fdividef(Tu_inv, R_minus_x_dot_theta + B_x) - Tu_inv_startZ;

        float idx_first = floorf(tau_low + 0.5f);  // first detector index
        const float idx_last = idx_first + 2.5f;

        // Algebraic simplification: l_phi and inv_hypot_u_arg perfectly cancel out
        const float hw_0 = fminf(tau_high, idx_first + 1.5f) - tau_low;
        const float hw_1 = tau_high - tau_low - hw_0;

        idx_first = idx_first + 0.5f + __fdividef(fmaxf(0.0f, fminf(tau_high - idx_first - 0.5f, 1.0f)), hw_0);
        // we don't need inverse cosine weighting (sqrtf(1.0f + u_arg * u_arg))
        const float bpWeight_l_phi = T_f.x * __fdividef(R_minus_x_dot_theta_inv, fmaxf(x_denom, y_denom));
        const float h_weight_0 = hw_0 * bpWeight_l_phi;
        const float h_weight_1 = hw_1 * bpWeight_l_phi;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            vals[k_offset] += tex2DLayered<float>(g, idx_first, iv + float(k_offset), l) * h_weight_0 +
                              tex2DLayered<float>(g, idx_last, iv + float(k_offset), l) * h_weight_1;
        }
    }
    float* f_ptr = f + idx;
    if (accum) {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr += vals[k_offset] * R;
            f_ptr += stride;
        }
    } else {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = vals[k_offset] * R;
            f_ptr += stride;
        }
    }
}
/**
 * PBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Pixel or Voxel Interval
 * - rFOVsq: Radius of the field of view squared
 **/
__global__ void parallelBeamBackprojectorKernel_SF(cudaTextureObject_t g, int4 N_g, float4 T_g, float4 startVals_g,
                                                   float* __restrict__ f, int4 N_f, float4 T_f, float4 startVals_f,
                                                   const float rFOVsq, const float2* __restrict__ phis_trig,
                                                   bool accum) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_SLICES_PER_THREAD;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 stride = uint64(N_f.y * N_f.x);
    uint64 idx = uint64(k) * stride + uint64(j * N_f.x + i);
    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;

    if (x * x + y * y > rFOVsq) {
        float* f_ptr = f + idx;
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = 0.0f;
            f_ptr += stride;
        }
        return;
    }
    const float scalar = T_f.x * T_f.y / T_g.z;

    const float T_u_inv = __fdividef(1.0f, T_g.z);
    const float C_num = 0.5f * T_u_inv * T_f.x;
    const float C_mult = __fdividef(T_f.x * C_num, scalar);

    const float x_mult = x * T_u_inv;
    const float y_mult = y * T_u_inv;
    const float s_shift = -startVals_g.z * T_u_inv;

    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float iv = float(k) + 0.5f;

#pragma unroll 2
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float C = C_num * fmaxf(fabsf(cos_phi), fabsf(sin_phi));
        float s_arg = s_shift - sin_phi * x_mult + cos_phi * y_mult;
        const float ds = modf(s_arg, &s_arg);
        const float s_ind_A =
            s_arg - __fdividef(C_mult, C) * fmaxf(0.0f, fminf(0.5f, C + ds) + fminf(0.5f, C - ds)) + 1.5f;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            vals[k_offset] += tex2DLayered<float>(g, s_ind_A, iv + float(k_offset), l);
        }
    }

    float* f_ptr = f + idx;
    if (accum) {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr += vals[k_offset] * scalar;
            f_ptr += stride;
        }
    } else {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = vals[k_offset] * scalar;
            f_ptr += stride;
        }
    }
}

bool backproject_SF(float* g, float* f, parameters* params) {
    if (g == NULL || f == NULL || params == NULL || params->allDefined() == false) return false;
    cudaError_t cudaStatus = cudaSuccess;

    int4 N_f;
    float4 T_f;
    float4 startVal_f;
    setVolumeParams(params, N_f, T_f, startVal_f);

    float* dev_phis = params->phis;

    int4 N_g;
    float4 T_g;
    float4 startVal_g;
    setProjectionParams(params, N_g, T_g, startVal_g, true);

    float2* dev_phis_trig = get_phis_trig(dev_phis, N_g.x);
    const float rFOV = params->rFOV();
    const float rFOVsq = rFOV * rFOV;

    // Call Kernels in Chunks
    const int maxAnglesPerChunk = 2048;
    bool accum = false;
    for (int startAngle = 0; startAngle < N_g.x; startAngle += maxAnglesPerChunk) {
        int numAnglesThisChunk = std::min(N_g.x - startAngle, maxAnglesPerChunk);

        int4 N_g_chunk = N_g;
        N_g_chunk.x = numAnglesThisChunk;

        // Get or Create Texture using Cache (based on chunk size)
        char key_buf[128];
        sprintf(key_buf, "proj_%d_%d_%d_%d", N_g_chunk.x, N_g_chunk.y, N_g_chunk.z, (int)params->doExtrapolation);
        std::string key(key_buf);

        cudaTextureObject_t d_data_txt = 0;
        cudaArray* d_data_array = nullptr;

        backprojector_cache::mutex.lock();
        auto it = backprojector_cache::cache.find(key);
        if (it == backprojector_cache::cache.end()) {
            cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
            cudaMalloc3DArray(&d_data_array, &channelDesc, make_cudaExtent(N_g_chunk.z, N_g_chunk.y, N_g_chunk.x),
                              cudaArrayLayered);

            cudaResourceDesc resDesc;
            memset(&resDesc, 0, sizeof(resDesc));
            resDesc.resType = cudaResourceTypeArray;
            resDesc.res.array.array = (cudaArray_t)d_data_array;

            cudaTextureDesc texDesc;
            memset(&texDesc, 0, sizeof(texDesc));
            texDesc.readMode = cudaReadModeElementType;
            texDesc.normalizedCoords = false;
            texDesc.filterMode = cudaFilterModeLinear;
            texDesc.addressMode[0] = params->doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;
            texDesc.addressMode[1] = params->doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;
            texDesc.addressMode[2] = params->doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;

            cudaCreateTextureObject(&d_data_txt, &resDesc, &texDesc, nullptr);

            backprojector_cache::TextureCacheEntry entry;
            entry.d_array = d_data_array;
            entry.d_tex = d_data_txt;
            entry.N = N_g_chunk;
            entry.useExtrapolation = params->doExtrapolation;
            backprojector_cache::cache[key] = entry;
            backprojector_cache::order.push_back(key);

            if (backprojector_cache::order.size() > backprojector_cache::MAX_CACHE_SIZE) {
                backprojector_cache::cache.extract(backprojector_cache::order.front()).mapped().clear();
                backprojector_cache::order.pop_front();
            }
        } else {
            d_data_array = it->second.d_array;
            d_data_txt = it->second.d_tex;
        }
        backprojector_cache::mutex.unlock();

        // Copy chunk data
        cudaMemcpy3DParms copyParams = {0};
        copyParams.extent = make_cudaExtent(N_g_chunk.z, N_g_chunk.y, N_g_chunk.x);
        copyParams.kind = cudaMemcpyDeviceToDevice;
        copyParams.srcPtr =
            make_cudaPitchedPtr(g + uint64(startAngle) * uint64(N_g.y * N_g.z), (size_t)N_g_chunk.z * sizeof(float),
                                (size_t)N_g_chunk.z, (size_t)N_g_chunk.y);
        copyParams.dstArray = (cudaArray_t)d_data_array;
        cudaMemcpy3D(&copyParams);

        // Kernel Launch for this chunk
        dim3 dimBlock = setBlockSize(N_f);
        dim3 dimGrid = setGridSize(N_f, dimBlock);

        int4 N_f_mod = make_int4(N_f.x, N_f.y, int(ceil(float(N_f.z) / float(NUM_SLICES_PER_THREAD))), N_f.w);
        dim3 dimBlock_slab = setBlockSize(N_f_mod);
        dim3 dimGrid_slab = setGridSize(N_f_mod, dimBlock_slab);
        // Helical Geometry is not supported currently
        if (params->helicalPitch != 0.0 && (params->geometry == parameters::CONE)) {
            //     float q_helical = float(params->helicalFBPWeight);
            //     float weightFcnParameter = float(-2.0 / ((1.0 - q_helical) * (1.0 - q_helical)));
            //     float weightFcnTransition = float((q_helical + 1.0) / 2.0);
            //     float v_min_inv = float((params->v(0) - 0.5 * params->pixelHeight) / params->sdd);
            //     v_min_inv = float(1.0 / v_min_inv);
            //     float v_max_inv = float((params->v(params->numRows - 1) + 0.5 * params->pixelHeight) /
            //     params->sdd); v_max_inv = float(1.0 / v_max_inv); float phi_start = params->phi_start; float
            //     phi_end = params->phi_end; if (phi_start > phi_end) std::swap(phi_start, phi_end);

            //     cudaMemcpyToSymbol(d_q_helical, &q_helical, sizeof(float));
            //     cudaMemcpyToSymbol(d_v_min_inv, &v_min_inv, sizeof(float));
            //     cudaMemcpyToSymbol(d_v_max_inv, &v_max_inv, sizeof(float));
            //     cudaMemcpyToSymbol(d_weightFcnTransition, &weightFcnTransition, sizeof(float));
            //     cudaMemcpyToSymbol(d_weightFcnParameter, &weightFcnParameter, sizeof(float));
            //     cudaMemcpyToSymbol(d_phi_start, &phi_start, sizeof(float));
            //     cudaMemcpyToSymbol(d_phi_end, &phi_end, sizeof(float));

            //     if (params->detectorType == params->FLAT) {
            //         coneBeamWeightedHelicalBackprojectorKernel_vox<<<dimGrid, dimBlock>>>(
            //             d_data_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod,
            //             params->sdd, params->tau, dev_phis + startAngle, dev_phis_trig + startAngle);
            //     } else {
            //         curvedConeBeamWeightedHelicalBackprojectorKernel_vox<<<dimGrid, dimBlock>>>(
            //             d_data_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod,
            //             params->sdd, params->tau, dev_phis + startAngle, dev_phis_trig + startAngle);
            printf("Helical Geometry is not supported currently\n");
        } else if (params->geometry == parameters::PARALLEL) {
            parallelBeamBackprojectorKernel_SF<<<dimGrid_slab, dimBlock_slab>>>(d_data_txt, N_g_chunk, T_g, startVal_g,
                                                                                f, N_f, T_f, startVal_f, rFOVsq,
                                                                                dev_phis_trig + startAngle, accum);
        } else if (params->geometry == parameters::FAN) {
            fanBeamBackprojectorKernel_SF<<<dimGrid_slab, dimBlock_slab>>>(
                d_data_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau,
                rFOVsq, dev_phis_trig + startAngle, accum);
        } else if (params->geometry == parameters::CONE) {
            float z_thres = fabsf(tanf(params->accurately));
            if (params->detectorType == parameters::FLAT || params->detectorType == parameters::CURVED) {
                float top_f = (-params->sod * z_thres - startVal_f.z) / T_f.z;
                int top_aligned = int(ceil(top_f / float(NUM_SLICES_PER_THREAD))) * NUM_SLICES_PER_THREAD;
                if (top_aligned < 0) top_aligned = 0;
                if (top_aligned > N_f.z) top_aligned = N_f.z;

                float mid_f = (params->sod * z_thres - startVal_f.z) / T_f.z;
                int mid_aligned = int(floor(mid_f / float(NUM_SLICES_PER_THREAD))) * NUM_SLICES_PER_THREAD;
                if (mid_aligned < top_aligned) mid_aligned = top_aligned;
                if (mid_aligned > N_f.z) mid_aligned = N_f.z;

                int numZ_top = top_aligned;  // Region 1 (Top, accurately = true)
                if (numZ_top > 0) {
                    int4 N_f_top = make_int4(N_f.x, N_f.y, numZ_top, N_f.w);
                    int4 N_f_mod_top =
                        make_int4(N_f.x, N_f.y, int(ceil(float(numZ_top) / float(NUM_SLICES_PER_THREAD))), N_f.w);
                    dim3 dimBlock_top = setBlockSize(N_f_mod_top);
                    dim3 dimGrid_top = setGridSize(N_f_mod_top, dimBlock_top);
                    float4 startVal_f_top = startVal_f;
                    float* f_top = f;
                    if (params->detectorType == parameters::FLAT) {
                        coneBeamBackprojectorKernel_SF<true><<<dimGrid_top, dimBlock_top>>>(
                            d_data_txt, N_g_chunk, T_g, startVal_g, f_top, N_f_top, T_f, startVal_f_top, params->sod,
                            params->sdd, params->tau, rFOVsq, dev_phis_trig + startAngle, accum);
                    } else {
                        curvedConeBeamBackprojectorKernel_SF<true><<<dimGrid_top, dimBlock_top>>>(
                            d_data_txt, N_g_chunk, T_g, startVal_g, f_top, N_f_top, T_f, startVal_f_top, params->sod,
                            params->sdd, params->tau, rFOVsq, dev_phis_trig + startAngle, accum);
                    }
                }

                int numZ_mid = mid_aligned - top_aligned;  // Region 2 (Middle, accurately = false)
                if (numZ_mid > 0) {
                    int4 N_f_mid = make_int4(N_f.x, N_f.y, numZ_mid, N_f.w);
                    int4 N_f_mod_mid =
                        make_int4(N_f.x, N_f.y, int(ceil(float(numZ_mid) / float(NUM_SLICES_PER_THREAD))), N_f.w);
                    dim3 dimBlock_mid = setBlockSize(N_f_mod_mid);
                    dim3 dimGrid_mid = setGridSize(N_f_mod_mid, dimBlock_mid);
                    float4 startVal_f_mid = startVal_f;
                    startVal_f_mid.z += float(top_aligned) * T_f.z;
                    float* f_mid = f + uint64(top_aligned) * uint64(N_f.x * N_f.y);
                    if (params->detectorType == parameters::FLAT) {
                        coneBeamBackprojectorKernel_SF<false><<<dimGrid_mid, dimBlock_mid>>>(
                            d_data_txt, N_g_chunk, T_g, startVal_g, f_mid, N_f_mid, T_f, startVal_f_mid, params->sod,
                            params->sdd, params->tau, rFOVsq, dev_phis_trig + startAngle, accum);
                    } else {
                        curvedConeBeamBackprojectorKernel_SF<false><<<dimGrid_mid, dimBlock_mid>>>(
                            d_data_txt, N_g_chunk, T_g, startVal_g, f_mid, N_f_mid, T_f, startVal_f_mid, params->sod,
                            params->sdd, params->tau, rFOVsq, dev_phis_trig + startAngle, accum);
                    }
                }

                int numZ_bot = N_f.z - mid_aligned;  // Region 3 (Bottom, accurately = true)
                if (numZ_bot > 0) {
                    int4 N_f_bot = make_int4(N_f.x, N_f.y, numZ_bot, N_f.w);
                    int4 N_f_mod_bot =
                        make_int4(N_f.x, N_f.y, int(ceil(float(numZ_bot) / float(NUM_SLICES_PER_THREAD))), N_f.w);
                    dim3 dimBlock_bot = setBlockSize(N_f_mod_bot);
                    dim3 dimGrid_bot = setGridSize(N_f_mod_bot, dimBlock_bot);
                    float4 startVal_f_bot = startVal_f;
                    startVal_f_bot.z += float(mid_aligned) * T_f.z;
                    float* f_bot = f + uint64(mid_aligned) * uint64(N_f.x * N_f.y);
                    if (params->detectorType == parameters::FLAT) {
                        coneBeamBackprojectorKernel_SF<true><<<dimGrid_bot, dimBlock_bot>>>(
                            d_data_txt, N_g_chunk, T_g, startVal_g, f_bot, N_f_bot, T_f, startVal_f_bot, params->sod,
                            params->sdd, params->tau, rFOVsq, dev_phis_trig + startAngle, accum);
                    } else {
                        curvedConeBeamBackprojectorKernel_SF<true><<<dimGrid_bot, dimBlock_bot>>>(
                            d_data_txt, N_g_chunk, T_g, startVal_g, f_bot, N_f_bot, T_f, startVal_f_bot, params->sod,
                            params->sdd, params->tau, rFOVsq, dev_phis_trig + startAngle, accum);
                    }
                }
            }
        } else {
            c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);
            return false;
        }
        accum = true;
    }

    // pull result off GPU
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "kernel failed!\n");
        fprintf(stderr, "error name: %s\n", cudaGetErrorName(cudaStatus));
        fprintf(stderr, "error msg: %s\n", cudaGetErrorString(cudaStatus));
    }

    // Clean up
    c10::cuda::CUDACachingAllocator::raw_delete(dev_phis_trig);

    return true;
}
