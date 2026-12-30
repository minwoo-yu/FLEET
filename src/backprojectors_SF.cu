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
#include "../include/cuda_utils.cuh"
#include "cuda_runtime.h"

/**
 * Compute 3-tap (idx0, idx0+1, idx0+2) horizontal separable-footprint overlap weights for one voxel
 * Params:
 * - x_dot_theta_perp:        Signed distance from center ray axis to voxel (x, y) along horizontal axis u
 * - R_minus_x_dot_theta:     Depth from source to voxel (x, y) along view axis
 * - R_minus_x_dot_theta_inv: Reciprocal of R_minus_x_dot_theta
 * - sin_phi, cos_phi:        View angle trig values
 * - T_x_over_2:              Half voxel width (0.5 * T_f.x)
 * - one_over_Tu, u0_over_Tu: 1 / T_g.z, startVals_g.z / T_g.z
 * - ray_denom:               Output max(|ray_dir_y|, |ray_dir_x|) for path-length weighting
 * - idx0:                    Output starting detector column index of the 3-tap footprint
 * - hWeight_0..hWeight_2:    Output horizontal overlap weights for detector columns [idx0, idx0+1, idx0+2]
 **/
template <bool isCurved>
__device__ __forceinline__ void compute_hweights(float x_dot_theta_perp, float R_minus_x_dot_theta,
                                                 float R_minus_x_dot_theta_inv, float sin_phi, float cos_phi,
                                                 float T_x_over_2, float one_over_Tu, float u0_over_Tu,
                                                 float& ray_denom, int& idx0, float& hWeight_0, float& hWeight_1,
                                                 float& hWeight_2) {
    const float sin_Tx = sin_phi * T_x_over_2;
    const float cos_Tx = cos_phi * T_x_over_2;

    const float u_arg = x_dot_theta_perp * R_minus_x_dot_theta_inv;  // tan(\gamma)
    const float ray_dir_y = fabsf(u_arg * cos_phi - sin_phi);
    const float ray_dir_x = fabsf(u_arg * sin_phi + cos_phi);
    ray_denom = fmaxf(ray_dir_y, ray_dir_x);
    // Half-voxel edge offsets for numerator (A: horizontal u) and denominator (B: source depth)
    const bool y_dominant = (ray_dir_y > ray_dir_x);
    const float A = fabsf(y_dominant ? sin_Tx : cos_Tx);
    const float B = y_dominant ? ((sin_phi < 0.0f) ? -cos_Tx : cos_Tx) : ((cos_phi < 0.0f) ? sin_Tx : -sin_Tx);
    // Projected detector column indices (float) of voxel (x, y)'s left/right edges
    float u_low, u_high;
    if constexpr (isCurved) {
        u_low = atanf((x_dot_theta_perp - A) * __fdividef(1.0f, R_minus_x_dot_theta - B)) * one_over_Tu - u0_over_Tu;
        u_high = atanf((x_dot_theta_perp + A) * __fdividef(1.0f, R_minus_x_dot_theta + B)) * one_over_Tu - u0_over_Tu;
    } else {
        u_low = (x_dot_theta_perp - A) * __fdividef(one_over_Tu, R_minus_x_dot_theta - B) - u0_over_Tu;
        u_high = (x_dot_theta_perp + A) * __fdividef(one_over_Tu, R_minus_x_dot_theta + B) - u0_over_Tu;
    }

    idx0 = int(floorf(u_low + 0.5f));
    const float b0 = float(idx0) + 0.5f;
    const float width = fmaxf(0.0f, u_high - u_low);
    hWeight_0 = fmaxf(0.0f, fminf(u_high, b0) - u_low);
    hWeight_1 = fmaxf(0.0f, fminf(u_high, b0 + 1.0f) - b0);
    hWeight_2 = fmaxf(0.0f, width - hWeight_0 - hWeight_1);
}

/**
 * CBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.z, N_f.y, N_f.x] Volume z x Volume y x Volume x
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved, bool accurately, bool doExtrapolation>
__global__ void coneBeamBackprojectorKernel_SF(const float* __restrict__ g, const int4 N_g, const float4 T_g,
                                               const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                               const float4 T_f, const float4 startVals_f, const float R,
                                               const float tau, const float rFOVsq,
                                               const float2* __restrict__ phis_trig) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_S;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 slice_stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * slice_stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    const float z = k * T_f.z + startVals_f.z;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, slice_stride);
        return;
    }

    const float T_x_over_2 = 0.5f * T_f.x;
    const float v0_over_Tv = __fdividef(startVals_g.y, T_g.y);
    const float Tz_over_Tv = __fdividef(T_f.z, T_g.y);
    const float one_over_Tu = __fdividef(1.0f, T_g.z);
    const float u0_over_Tu = startVals_g.z * one_over_Tu;
    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);

    float vals[NUM_S] = {0.0f};
    const float v_phi_x_start_num = __fdividef(z, T_g.y);

#pragma unroll 1
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;   // horizontal offset from ray axis
        const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;  // depth from source to (x,y)
        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

        float ray_denom, hWeight_0, hWeight_1, hWeight_2;
        int idx0;
        compute_hweights<isCurved>(x_dot_theta_perp, R_minus_x_dot_theta, R_minus_x_dot_theta_inv, sin_phi, cos_phi,
                                   T_x_over_2, one_over_Tu, u0_over_Tu, ray_denom, idx0, hWeight_0, hWeight_1,
                                   hWeight_2);

        float bpWeight_l_phi, v_denom_inv;  // XY path-length weight, distance or depth
        if constexpr (isCurved) {
            const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
            const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
            const float d2 = dx * dx + dy * dy;
            v_denom_inv = rsqrtf(d2);  // Euclidean distance
            bpWeight_l_phi = T_f.x * __fdividef(d2 * v_denom_inv, fmaxf(dx, dy));
        } else {
            bpWeight_l_phi = __fdividef(T_f.x, ray_denom);
            v_denom_inv = R_minus_x_dot_theta_inv;  // same depth for flat detector
        }
        // pre-clamped column indices
        const int c0 = min(max(idx0, 0), N_g.z - 1);
        const int c1 = min(max(idx0 + 1, 0), N_g.z - 1);
        const int c2 = min(max(idx0 + 2, 0), N_g.z - 1);
        const float h0 = (doExtrapolation || (idx0 >= 0 && idx0 < N_g.z)) ? (hWeight_0 * bpWeight_l_phi) : 0.0f;
        const float h1 = (doExtrapolation || (idx0 + 1 >= 0 && idx0 + 1 < N_g.z)) ? (hWeight_1 * bpWeight_l_phi) : 0.0f;
        const float h2 = (doExtrapolation || (idx0 + 2 >= 0 && idx0 + 2 < N_g.z)) ? (hWeight_2 * bpWeight_l_phi) : 0.0f;

        const float v_phi_x_step_A = Tz_over_Tv * v_denom_inv;
        const float v_phi_x_step_half = 0.5f * v_phi_x_step_A;
        const float v_phi_x_first = v_phi_x_start_num * v_denom_inv - v0_over_Tv;
        const float v_lo_first = v_phi_x_first - v_phi_x_step_half;
        const float v_hi_last = v_phi_x_first + float(NUM_S - 1) * v_phi_x_step_A + v_phi_x_step_half;
        const float* view_ptr = g + uint64(l) * view_stride;

        if constexpr (doExtrapolation) {
            const bool below = (v_hi_last <= 0.5f);
            const bool above = (v_lo_first >= float(N_g.y) - 1.5f);
            if (below || above) {
                const float* rp = view_ptr + (below ? 0 : N_g.y - 1) * N_g.z;
                const float val =
                    fmaf(h0, __ldg(rp + c0), fmaf(h1, __ldg(rp + c1), h2 * __ldg(rp + c2))) * v_phi_x_step_A;
#pragma unroll
                for (int k_offset = 0; k_offset < NUM_S; k_offset++) vals[k_offset] += val;
                continue;
            }
        } else {
            if (v_hi_last <= -0.5f || v_lo_first >= float(N_g.y) - 0.5f) continue;
        }

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
            const float v_phi_x = v_phi_x_first + k_offset * v_phi_x_step_A;
            const float v_lo = v_phi_x - v_phi_x_step_half;  // footprint's bottom edge
            const float v_hi = v_phi_x + v_phi_x_step_half;  // footprint's top edge
            const int r0 = int(floorf(v_lo + 0.5f));         // starting detector row index
            const float rb0 = float(r0) + 0.5f;              // border between row r0 & r0+1

            float vWeight_0 = fmaxf(0.0f, fminf(v_hi, rb0) - v_lo);
            float vWeight_1 = accurately ? fmaxf(0.0f, fminf(v_hi, rb0 + 1.0f) - rb0) : (v_phi_x_step_A - vWeight_0);
            float vWeight_2 = accurately ? fmaxf(0.0f, v_phi_x_step_A - vWeight_0 - vWeight_1) : 0.0f;
            if constexpr (!doExtrapolation) {
                if (r0 < 0 || r0 >= N_g.y) vWeight_0 = 0.0f;
                if (r0 + 1 < 0 || r0 + 1 >= N_g.y) vWeight_1 = 0.0f;
                if constexpr (accurately) {
                    if (r0 + 2 < 0 || r0 + 2 >= N_g.y) vWeight_2 = 0.0f;
                }
            }
            // rp*: clamped row pointers; hr*: horizontal 3-tap weighted sum per row
            const float* rp0 = view_ptr + min(max(r0, 0), N_g.y - 1) * N_g.z;
            const float* rp1 = view_ptr + min(max(r0 + 1, 0), N_g.y - 1) * N_g.z;
            const float hr0 = fmaf(h0, __ldg(rp0 + c0), fmaf(h1, __ldg(rp0 + c1), h2 * __ldg(rp0 + c2)));
            const float hr1 = fmaf(h0, __ldg(rp1 + c0), fmaf(h1, __ldg(rp1 + c1), h2 * __ldg(rp1 + c2)));
            float acc = fmaf(vWeight_0, hr0, vWeight_1 * hr1);
            if constexpr (accurately) {
                if (vWeight_2 > 0.0f) {
                    const float* rp2 = view_ptr + min(max(r0 + 2, 0), N_g.y - 1) * N_g.z;
                    const float hr2 = fmaf(h0, __ldg(rp2 + c0), fmaf(h1, __ldg(rp2 + c1), h2 * __ldg(rp2 + c2)));
                    acc = fmaf(vWeight_2, hr2, acc);
                }
            }
            vals[k_offset] += acc;
        }
    }
    store_slices(f + idx, slice_stride, vals, 1.0f);
}

/**
 * FBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.z, N_f.y, N_f.x] Volume z x Volume y x Volume x
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved, bool doWeight, bool doExtrapolation>
__global__ void fanBeamBackprojectorKernel_SF(const float* __restrict__ g, const int4 N_g, const float4 T_g,
                                              const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                              const float4 T_f, const float4 startVals_f, const float R,
                                              const float tau, const float rFOVsq,
                                              const float2* __restrict__ phis_trig) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_S;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 slice_stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * slice_stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, slice_stride);
        return;
    }

    float vals[NUM_S] = {0.0f};
    const float T_x_over_2 = 0.5f * T_f.x;
    const float one_over_Tu = __fdividef(1.0f, T_g.z);
    const float u0_over_Tu = startVals_g.z * one_over_Tu;
    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);
    const uint64 row_off = uint64(k) * uint64(N_g.z);

    if (k + NUM_S <= N_g.y) {
#pragma unroll 2
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;

            const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;   // horizontal offset from ray axis
            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;  // depth from source to (x,y)
            const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

            float ray_denom, hWeight_0, hWeight_1, hWeight_2;
            int idx0;
            compute_hweights<isCurved>(x_dot_theta_perp, R_minus_x_dot_theta, R_minus_x_dot_theta_inv, sin_phi, cos_phi,
                                       T_x_over_2, one_over_Tu, u0_over_Tu, ray_denom, idx0, hWeight_0, hWeight_1,
                                       hWeight_2);

            const float bpWeight_l_phi =  // XY path-length weight
                doWeight ? T_f.x * __fdividef(R_minus_x_dot_theta_inv, ray_denom) : __fdividef(T_f.x, ray_denom);
            const float h0 = hWeight_0 * bpWeight_l_phi;
            const float h1 = hWeight_1 * bpWeight_l_phi;
            const float h2 = hWeight_2 * bpWeight_l_phi;
            const float* base = g + uint64(l) * view_stride + row_off;

#pragma unroll
            for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                vals[k_offset] += load_g_3tap<doExtrapolation>(rp, idx0, N_g.z, h0, h1, h2);
            }
        }
    } else {
        const int z_end = N_g.y - k;
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;

            const float x_dot_theta_perp = cos_phi * y - sin_phi * x + tau;   // horizontal offset from ray axis
            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;  // depth from source to (x,y)
            const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R_minus_x_dot_theta);

            float ray_denom, hWeight_0, hWeight_1, hWeight_2;
            int idx0;
            compute_hweights<isCurved>(x_dot_theta_perp, R_minus_x_dot_theta, R_minus_x_dot_theta_inv, sin_phi, cos_phi,
                                       T_x_over_2, one_over_Tu, u0_over_Tu, ray_denom, idx0, hWeight_0, hWeight_1,
                                       hWeight_2);

            const float bpWeight_l_phi =  // XY path-length weight
                doWeight ? T_f.x * __fdividef(R_minus_x_dot_theta_inv, ray_denom) : __fdividef(T_f.x, ray_denom);
            const float h0 = hWeight_0 * bpWeight_l_phi;
            const float h1 = hWeight_1 * bpWeight_l_phi;
            const float h2 = hWeight_2 * bpWeight_l_phi;
            const float* base = g + uint64(l) * view_stride + row_off;

            for (int k_offset = 0; k_offset < z_end; k_offset++) {
                const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                vals[k_offset] += load_g_3tap<doExtrapolation>(rp, idx0, N_g.z, h0, h1, h2);
            }
        }
    }
    store_slices(f + idx, slice_stride, vals, doWeight ? R : 1.0f);
}

/**
 * PBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.z, N_f.y, N_f.x] Volume z x Volume y x Volume x
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool doExtrapolation>
__global__ void parallelBeamBackprojectorKernel_SF(const float* __restrict__ g, const int4 N_g, const float4 T_g,
                                                   const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                                   const float4 T_f, const float4 startVals_f, const float rFOVsq,
                                                   const float2* __restrict__ phis_trig) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_S;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 slice_stride = uint64(N_f.y) * uint64(N_f.x);
    uint64 idx = uint64(k) * slice_stride + uint64(j) * N_f.x + i;
    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;

    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, slice_stride);
        return;
    }
    const float scalar = T_f.x * T_f.y / T_g.z;

    const float T_x_over_2 = 0.5f * T_f.x;
    const float one_over_Tu = __fdividef(1.0f, T_g.z);
    const float u0_over_Tu = startVals_g.z * one_over_Tu;
    const float C_num = T_x_over_2 * one_over_Tu;

    const float x_mult = x * one_over_Tu;
    const float y_mult = y * one_over_Tu;
    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);
    const uint64 row_off = uint64(k) * uint64(N_g.z);

    float vals[NUM_S] = {0.0f};

    // Hoist slab bounds check outside the view loop so #pragma unroll keeps full LDG ILP
    if (k + NUM_S <= N_g.y) {
#pragma unroll 2
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;

            // 2-tap assumes voxelWidth * max(|cos|,|sin|) <= pixelWidth; upgrade path is 3-tap when C > 0.5
            const float C = C_num * fmaxf(fabsf(cos_phi), fabsf(sin_phi));
            float s_arg = cos_phi * y_mult - sin_phi * x_mult - u0_over_Tu;
            const float ds = modf(s_arg, &s_arg);
            const float s_ind =
                s_arg - __fdividef(0.5f, C) * fmaxf(0.0f, fminf(0.5f, C + ds) + fminf(0.5f, C - ds)) + 1.0f;
            const int idx0 = int(floorf(s_ind));
            const float alpha = s_ind - float(idx0);
            const float* base = g + uint64(l) * view_stride + row_off;

            if (doExtrapolation) {
                // pre-clamped column indices
                const int c0 = min(max(idx0, 0), N_g.z - 1);
                const int c1 = min(max(idx0 + 1, 0), N_g.z - 1);
#pragma unroll
                for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                    const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                    const float v0 = __ldg(rp + c0);
                    const float v1 = __ldg(rp + c1);
                    vals[k_offset] += fmaf(alpha, v1 - v0, v0);
                }
            } else {
                const bool valid_0 = (idx0 >= 0 && idx0 < N_g.z);
                const bool valid_1 = (idx0 + 1 >= 0 && idx0 + 1 < N_g.z);
#pragma unroll
                for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                    const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                    const float v0 = valid_0 ? __ldg(rp + idx0) : 0.0f;
                    const float v1 = valid_1 ? __ldg(rp + idx0 + 1) : 0.0f;
                    vals[k_offset] += fmaf(alpha, v1 - v0, v0);
                }
            }
        }
    } else {
        const int z_end = N_g.y - k;
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;

            const float C = C_num * fmaxf(fabsf(cos_phi), fabsf(sin_phi));
            float s_arg = cos_phi * y_mult - sin_phi * x_mult - u0_over_Tu;
            const float ds = modf(s_arg, &s_arg);
            const float s_ind =
                s_arg - __fdividef(0.5f, C) * fmaxf(0.0f, fminf(0.5f, C + ds) + fminf(0.5f, C - ds)) + 1.0f;
            const int idx0 = int(floorf(s_ind));
            const float alpha = s_ind - float(idx0);
            const float* base = g + uint64(l) * view_stride + row_off;

            for (int k_offset = 0; k_offset < z_end; k_offset++) {
                const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                if (doExtrapolation) {
                    // pre-clamped column indices
                    const int c0 = min(max(idx0, 0), N_g.z - 1);
                    const int c1 = min(max(idx0 + 1, 0), N_g.z - 1);
                    const float v0 = __ldg(rp + c0);
                    const float v1 = __ldg(rp + c1);
                    vals[k_offset] += fmaf(alpha, v1 - v0, v0);
                } else {
                    const float v0 = (idx0 >= 0 && idx0 < N_g.z) ? __ldg(rp + idx0) : 0.0f;
                    const float v1 = (idx0 + 1 >= 0 && idx0 + 1 < N_g.z) ? __ldg(rp + idx0 + 1) : 0.0f;
                    vals[k_offset] += fmaf(alpha, v1 - v0, v0);
                }
            }
        }
    }
    store_slices(f + idx, slice_stride, vals, scalar);
}

bool launchBackproject_SF(const float* g, const int4& N_g, const float4& T_g, const float4& startVals_g, float* f,
                          const int4& N_f, const float4& T_f, const float4& startVals_f, const parameters* params,
                          float rFOVsq, const float2* dev_phis_trig, bool doWeight) {
    // Helical Geometry is not supported currently
    if (params->helicalPitch != 0.0 && params->geometry == parameters::CONE) {
        printf("Helical Geometry is not supported currently\n");
        return false;
    }

    int4 N_f_mod = make_int4(N_f.x, N_f.y, int(ceil(float(N_f.z) / float(NUM_S))), N_f.w);
    const bool doExtrapolation = params->doExtrapolation;
    const bool isCurved = (params->detectorType != parameters::FLAT);
    const dim3 dimBlock(16, 16, 1);

    if (params->geometry == parameters::PARALLEL) {
        dim3 dimGrid = setGridSize(N_f_mod, dimBlock);
        if (doExtrapolation)
            parallelBeamBackprojectorKernel_SF<true><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, N_f, T_f,
                                                                            startVals_f, rFOVsq, dev_phis_trig);
        else
            parallelBeamBackprojectorKernel_SF<false><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, N_f, T_f,
                                                                             startVals_f, rFOVsq, dev_phis_trig);
    } else if (params->geometry == parameters::FAN) {
        dim3 dimGrid = setGridSize(N_f_mod, dimBlock);
        dispatch_bool3(isCurved, doWeight, doExtrapolation, [&](auto c, auto w, auto e) {
            fanBeamBackprojectorKernel_SF<c.value, w.value, e.value>
                <<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, N_f, T_f, startVals_f, params->sod, params->tau,
                                        rFOVsq, dev_phis_trig);
        });
    } else if (params->geometry == parameters::CONE) {
        int z_split1 = 0;
        int z_split2 = N_f.z;
        if (params->accurately <= 0.0f) {
            z_split2 = 0;
        } else if (params->accurately < float(PI * 0.5) - 1e-4f) {
            const double z_thres = tan(double(params->accurately));
            const double top_f = (-double(params->sod) * z_thres - startVals_f.z) / T_f.z;
            const double mid_f = (double(params->sod) * z_thres - startVals_f.z) / T_f.z;
            if (top_f >= N_f.z) {
                z_split1 = N_f.z;
            } else if (top_f > 0.0) {
                z_split1 = int(ceil(top_f / NUM_S)) * NUM_S;
                if (z_split1 > N_f.z) z_split1 = N_f.z;
            }
            if (mid_f <= z_split1) {
                z_split2 = z_split1;
            } else if (mid_f < N_f.z) {
                z_split2 = int(floor(mid_f / NUM_S)) * NUM_S;
                if (z_split2 < z_split1) z_split2 = z_split1;
            }
        }

        auto launchRegion = [&](int z_offset, int count, bool acc) {
            if (count <= 0) return;
            int4 N_sub = make_int4(N_f.x, N_f.y, count, N_f.w);
            int4 N_sub_mod = make_int4(N_f.x, N_f.y, int(ceil(float(count) / float(NUM_S))), N_f.w);
            dim3 dimGrid = setGridSize(N_sub_mod, dimBlock);
            float4 startVals_sub = startVals_f;
            startVals_sub.z += float(z_offset) * T_f.z;
            float* f_sub = f + uint64(z_offset) * uint64(N_f.x) * N_f.y;

            dispatch_bool3(isCurved, acc, doExtrapolation, [&](auto c, auto a, auto e) {
                coneBeamBackprojectorKernel_SF<c.value, a.value, e.value>
                    <<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f_sub, N_sub, T_f, startVals_sub, params->sod,
                                            params->tau, rFOVsq, dev_phis_trig);
            });
        };

        if (z_split1 == z_split2) {
            launchRegion(0, N_f.z, true);
        } else {
            launchRegion(0, z_split1, true);
            launchRegion(z_split1, z_split2 - z_split1, false);
            launchRegion(z_split2, N_f.z - z_split2, true);
        }
    } else {
        return false;
    }

    return true;
}
