////////////////////////////////////////////////////////////////////////////////
// Copyright 2023-2024 Kyle Champley
// LEAP project developers. See the LICENSE file for details.
// SPDX-License-Identifier: MIT
//
// LivermorE AI Projector for Computed Tomography (LEAP)
// -----------------------------------------------------------------------------
// Modified by Faster LivermorE Engine for computed Tomography (FLEET) Project
// Contributed by Minwoo Yu (2026)
//
// cuda module for the separable footprint backprojection
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/backprojectors_SF.cuh"
#include "../include/cuda_utils.h"
#include "cuda_runtime.h"

// Note that SF uses TMU twice as much as the voxel-driven method.
// This SF method is "accelerated method" from the original LEAP paper.
// If voxel size is too small or large, the performance will be degraded.

__device__ __forceinline__ void clear_slices(float* f_ptr, uint64 stride) {
#pragma unroll
    for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
        *f_ptr = 0.0f;
        f_ptr += stride;
    }
}

__device__ __forceinline__ void store_slices(float* f_ptr, uint64 stride, const float vals[NUM_SLICES_PER_THREAD],
                                             float scale, bool accum) {
    if (accum) {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr += vals[k_offset] * scale;
            f_ptr += stride;
        }
    } else {
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            *f_ptr = vals[k_offset] * scale;
            f_ptr += stride;
        }
    }
}

template <bool isCurved>
__device__ __forceinline__ void compute_sf_footprint(float x_dot_theta_perp, float R_minus_x_dot_theta,
                                                     float R_minus_x_dot_theta_inv, float sin_phi, float cos_phi,
                                                     float T_x_over_2, float Tu_inv, float Tu_inv_startZ,
                                                     float& x_denom, float& y_denom, float& idx_first, float& idx_last,
                                                     float& hw_0, float& hw_1) {
    const float sin_Tx = sin_phi * T_x_over_2;
    const float cos_Tx = cos_phi * T_x_over_2;

    float B_x = (sin_phi < 0.0f) ? -cos_Tx : cos_Tx;
    const float B_y = (cos_phi < 0.0f) ? sin_Tx : -sin_Tx;

    const float u_arg = x_dot_theta_perp * R_minus_x_dot_theta_inv;
    x_denom = fabsf(u_arg * cos_phi - sin_phi);
    y_denom = fabsf(u_arg * sin_phi + cos_phi);

    float A_x;
    if (x_denom > y_denom) {
        A_x = fabsf(sin_Tx);
    } else {
        A_x = fabsf(cos_Tx);
        B_x = B_y;
    }

    float tau_low, tau_high;
    if constexpr (isCurved) {
        tau_low =
            atanf((x_dot_theta_perp - A_x) * __fdividef(1.0f, R_minus_x_dot_theta - B_x)) * Tu_inv - Tu_inv_startZ;
        tau_high =
            atanf((x_dot_theta_perp + A_x) * __fdividef(1.0f, R_minus_x_dot_theta + B_x)) * Tu_inv - Tu_inv_startZ;
    } else {
        tau_low = (x_dot_theta_perp - A_x) * __fdividef(Tu_inv, R_minus_x_dot_theta - B_x) - Tu_inv_startZ;
        tau_high = (x_dot_theta_perp + A_x) * __fdividef(Tu_inv, R_minus_x_dot_theta + B_x) - Tu_inv_startZ;
    }

    idx_first = floorf(tau_low + 0.5f);  // first detector index
    idx_last = idx_first + 2.5f;

    hw_0 = fminf(tau_high, idx_first + 1.5f) - tau_low;
    hw_1 = (tau_high - tau_low) - hw_0;

    idx_first = idx_first + 0.5f + __fdividef(fmaxf(0.0f, fminf(tau_high - idx_first - 0.5f, 1.0f)), hw_0);
}

/**
 * CBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved, bool accurately>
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
    uint64 idx = uint64(k) * stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    const float z = k * T_f.z + startVals_f.z;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, stride);
        return;
    }

    const float T_x_over_2 = 0.5f * T_f.x;
    const float v0_over_Tv = __fdividef(startVals_g.y, T_g.y);
    const float Tz_over_Tv = __fdividef(T_f.z, T_g.y);
    const float Tu_inv = __fdividef(1.0f, T_g.z);
    const float Tu_inv_startZ = startVals_g.z * Tu_inv;

    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float v_phi_x_start_num = __fdividef(z, T_g.y);
#pragma unroll 2
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;
        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

        float x_denom, y_denom, idx_first, idx_last, hw_0, hw_1;
        compute_sf_footprint<isCurved>(x_dot_theta_perp, R_minus_x_dot_theta, R_minus_x_dot_theta_inv, sin_phi, cos_phi,
                                       T_x_over_2, Tu_inv, Tu_inv_startZ, x_denom, y_denom, idx_first, idx_last, hw_0,
                                       hw_1);

        float bpWeight_l_phi, v_denom_inv;
        if constexpr (isCurved) {
            const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
            const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
            const float dist_from_source = sqrtf(dx * dx + dy * dy);
            bpWeight_l_phi = T_f.x * __fdividef(dist_from_source, fmaxf(dx, dy));
            v_denom_inv = __fdividef(1.0f, dist_from_source);
        } else {
            bpWeight_l_phi = __fdividef(T_f.x, fmaxf(x_denom, y_denom));
            v_denom_inv = R_minus_x_dot_theta_inv;
        }

        const float h_weight_0 = hw_0 * bpWeight_l_phi;
        const float h_weight_1 = hw_1 * bpWeight_l_phi;

        const float v_phi_x_step_A = Tz_over_Tv * v_denom_inv;
        const float v_hpi_x_step_half = 0.5f * v_phi_x_step_A;
        const float v_phi_x_first = v_phi_x_start_num * v_denom_inv - v0_over_Tv;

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
    store_slices(f + idx, stride, vals, 1.0f, accum);
}

/**
 * FBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved, bool doWeight>
__global__ void fanBeamBackprojectorKernel_SF(cudaTextureObject_t g, int4 N_g, float4 T_g, float4 startVals_g,
                                              float* __restrict__ f, int4 N_f, float4 T_f, float4 startVals_f, float R,
                                              float D, float tau, const float rFOVsq,
                                              const float2* __restrict__ phis_trig, bool accum) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_SLICES_PER_THREAD;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, stride);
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

        const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;
        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

        float x_denom, y_denom, idx_first, idx_last, hw_0, hw_1;
        compute_sf_footprint<isCurved>(x_dot_theta_perp, R_minus_x_dot_theta, R_minus_x_dot_theta_inv, sin_phi, cos_phi,
                                       T_x_over_2, Tu_inv, Tu_inv_startZ, x_denom, y_denom, idx_first, idx_last, hw_0,
                                       hw_1);

        // we don't need inverse cosine weighting (sqrtf(1.0f + u_arg * u_arg))
        const float bpWeight_l_phi = doWeight ? T_f.x * __fdividef(R_minus_x_dot_theta_inv, fmaxf(x_denom, y_denom))
                                              : __fdividef(T_f.x, fmaxf(x_denom, y_denom));
        const float h_weight_0 = hw_0 * bpWeight_l_phi;
        const float h_weight_1 = hw_1 * bpWeight_l_phi;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            vals[k_offset] += tex2DLayered<float>(g, idx_first, iv + float(k_offset), l) * h_weight_0 +
                              tex2DLayered<float>(g, idx_last, iv + float(k_offset), l) * h_weight_1;
        }
    }
    store_slices(f + idx, stride, vals, doWeight ? R : 1.0f, accum);
}

/**
 * PBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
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

    const uint64 stride = uint64(N_f.y) * N_f.x;
    uint64 idx = uint64(k) * stride + uint64(j) * N_f.x + i;
    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;

    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, stride);
        return;
    }
    const float scalar = T_f.x * T_f.y / T_g.z;

    const float T_u_inv = __fdividef(1.0f, T_g.z);
    const float C_num = 0.5f * T_u_inv * T_f.x;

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
            s_arg - __fdividef(0.5f, C) * fmaxf(0.0f, fminf(0.5f, C + ds) + fminf(0.5f, C - ds)) + 1.5f;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            vals[k_offset] += tex2DLayered<float>(g, s_ind_A, iv + float(k_offset), l);
        }
    }
    store_slices(f + idx, stride, vals, scalar, accum);
}

bool launchBackproject_SF(cudaTextureObject_t g_txt, const int4& N_g_chunk, const float4& T_g, const float4& startVal_g,
                          float* f, const int4& N_f, const float4& T_f, const float4& startVal_f,
                          const parameters* params, float rFOVsq, const float2* dev_phis_trig, bool doWeight,
                          bool accum) {
    int4 N_f_mod = make_int4(N_f.x, N_f.y, int(ceil(float(N_f.z) / float(NUM_SLICES_PER_THREAD))), N_f.w);
    dim3 dimBlock_slab = setBlockSize(N_f_mod);
    dim3 dimGrid_slab = setGridSize(N_f_mod, dimBlock_slab);

    // Helical Geometry is not supported currently
    if (params->helicalPitch != 0.0 && (params->geometry == parameters::CONE)) {
        printf("Helical Geometry is not supported currently\n");
        return false;
    } else if (params->geometry == parameters::PARALLEL) {
        parallelBeamBackprojectorKernel_SF<<<dimGrid_slab, dimBlock_slab>>>(
            g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, rFOVsq, dev_phis_trig, accum);
    } else if (params->geometry == parameters::FAN) {
        const bool isCurved = (params->detectorType != parameters::FLAT);
        if (isCurved && doWeight)
            fanBeamBackprojectorKernel_SF<true, true><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else if (isCurved)
            fanBeamBackprojectorKernel_SF<true, false><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else if (doWeight)
            fanBeamBackprojectorKernel_SF<false, true><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else
            fanBeamBackprojectorKernel_SF<false, false><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
    } else if (params->geometry == parameters::CONE) {
        const bool isCurved = (params->detectorType != parameters::FLAT);
        float z_thres = fabsf(tanf(params->accurately));
        float top_f = (-params->sod * z_thres - startVal_f.z) / T_f.z;
        int z_split1 = int(ceil(top_f / float(NUM_SLICES_PER_THREAD))) * NUM_SLICES_PER_THREAD;
        if (z_split1 < 0) z_split1 = 0;
        if (z_split1 > N_f.z) z_split1 = N_f.z;

        float mid_f = (params->sod * z_thres - startVal_f.z) / T_f.z;
        int z_split2 = int(floor(mid_f / float(NUM_SLICES_PER_THREAD))) * NUM_SLICES_PER_THREAD;
        if (z_split2 < z_split1) z_split2 = z_split1;
        if (z_split2 > N_f.z) z_split2 = N_f.z;

        auto launchRegion = [&](int z_offset, int count, bool acc) {
            if (count <= 0) return;
            int4 N_sub = make_int4(N_f.x, N_f.y, count, N_f.w);
            int4 N_sub_mod = make_int4(N_f.x, N_f.y, int(ceil(float(count) / float(NUM_SLICES_PER_THREAD))), N_f.w);
            dim3 dimBlock = setBlockSize(N_sub_mod);
            dim3 dimGrid = setGridSize(N_sub_mod, dimBlock);
            float4 startVal_sub = startVal_f;
            startVal_sub.z += float(z_offset) * T_f.z;
            float* f_sub = f + uint64(z_offset) * uint64(N_f.x) * N_f.y;

            if (isCurved && acc)
                coneBeamBackprojectorKernel_SF<true, true><<<dimGrid, dimBlock>>>(g_txt, N_g_chunk, T_g, startVal_g, f_sub, N_sub, T_f, startVal_sub, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
            else if (isCurved)
                coneBeamBackprojectorKernel_SF<true, false><<<dimGrid, dimBlock>>>(g_txt, N_g_chunk, T_g, startVal_g, f_sub, N_sub, T_f, startVal_sub, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
            else if (acc)
                coneBeamBackprojectorKernel_SF<false, true><<<dimGrid, dimBlock>>>(g_txt, N_g_chunk, T_g, startVal_g, f_sub, N_sub, T_f, startVal_sub, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
            else
                coneBeamBackprojectorKernel_SF<false, false><<<dimGrid, dimBlock>>>(g_txt, N_g_chunk, T_g, startVal_g, f_sub, N_sub, T_f, startVal_sub, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        };

        launchRegion(0, z_split1, true);
        launchRegion(z_split1, z_split2 - z_split1, false);
        launchRegion(z_split2, N_f.z - z_split2, true);
    } else {
        return false;
    }

    return true;
}
