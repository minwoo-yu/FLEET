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
// cuda module for the separable footprint forward projection
////////////////////////////////////////////////////////////////////////////////

#include <c10/cuda/CUDACachingAllocator.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <type_traits>

#include "../include/cuda_utils.cuh"
#include "../include/projectors_SF.cuh"
#include "cuda_runtime.h"

/**
 * Compute 3-tap (i, i+1, i+2-th or j...) horizontal separable-footprint overlap weights for one detector column
 * Params:
 * - num_low, num_high:     Signed distance from center ray axis to i-th voxel's edges along horizontal axis u
 * - denom_low, denom_high: Depth from the source to i-th voxel's edges along view axis (scaled by T_g.z if flat)
 * - d_num, d_denom:        Changes in horizontal offset and source depth per +1 voxel step along the active axis
 * - next_is_left:          True if i+1-th voxel projects left of i-th on u-axis, false if right
 * - t_low, t_high:         tan() of pixel n's left/right edges, for comparing r=num/denom before atanf()
 * - n_minus_half, n_plus_half: Pixel n's [left, right] bounds (curved: n±0.5; flat: shifted by +startVals_g.z/T_g.z)
 * - one_over_Tu, u0_over_Tu:   1 / T_g.z, startVals_g.z / T_g.z
 * - hWeight_0..hWeight_2:  Output horizontal weights for 3 consecutive voxels
 **/
template <bool isCurved>
__device__ __forceinline__ void compute_hweights(float num_low, float num_high, float denom_low, float denom_high,
                                                 float d_num, float d_denom, bool next_is_left, float t_low,
                                                 float t_high, float n_minus_half, float n_plus_half, float one_over_Tu,
                                                 float u0_over_Tu, float& hWeight_0, float& hWeight_1,
                                                 float& hWeight_2) {
    if constexpr (!isCurved) {  // for flat panel detector
        hWeight_0 = fmaxf(0.0f, fminf(num_high / denom_high, n_plus_half) - fmaxf(num_low / denom_low, n_minus_half));
        hWeight_1 = fmaxf(0.0f, fminf((num_high + d_num) / (denom_high + d_denom), n_plus_half) -
                                    fmaxf((num_low + d_num) / (denom_low + d_denom), n_minus_half));
    } else {                                      // for curved detector
        const float r_low = num_low / denom_low;  // tan() of rays through the i-th voxel's left/right edges
        const float r_high = num_high / denom_high;
        if (r_low <= t_low && r_high >= t_high) {  // if the i-th voxel 100% covers detector pixel n
            hWeight_0 = 1.0f;
            hWeight_1 = 0.0f;
            hWeight_2 = 0.0f;
            return;
        }
        const float u_low = (r_low <= t_low)    ? n_minus_half                              // out of the left edge
                            : (r_low >= t_high) ? n_plus_half                               // out of the right edge
                                                : atanf(r_low) * one_over_Tu - u0_over_Tu;  // inside of the pixel
        const float u_high = (r_high <= t_low)    ? n_minus_half
                             : (r_high >= t_high) ? n_plus_half
                                                  : atanf(r_high) * one_over_Tu - u0_over_Tu;
        hWeight_0 = fmaxf(0.0f, u_high - u_low);  // i-th voxel weight

        const float r_next =  // tan() value from i+1-th voxel's outside edge (away from i-th voxel)
            ((next_is_left ? num_low : num_high) + d_num) / ((next_is_left ? denom_low : denom_high) + d_denom);
        if (next_is_left) {
            if (r_low <= t_low || r_next >= t_high) {  // left outside or right outside (non-overlapping)
                hWeight_1 = 0.0f;
            } else {  // overlapping
                const float u_next = (r_next <= t_low) ? n_minus_half : atanf(r_next) * one_over_Tu - u0_over_Tu;
                hWeight_1 = fmaxf(0.0f, u_low - u_next);
            }
        } else {
            if (r_high >= t_high || r_next <= t_low) {
                hWeight_1 = 0.0f;
            } else {
                const float u_next = (r_next >= t_high) ? n_plus_half : atanf(r_next) * one_over_Tu - u0_over_Tu;
                hWeight_1 = fmaxf(0.0f, u_next - u_high);
            }
        }
    }
    hWeight_2 = fmaxf(0.0f, 1.0f - hWeight_1 - hWeight_0);  // sum = 1
}

/**
 * CBCT forward projection kernel
 * Shapes:
 * - g:   [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f:   [N_f.z, N_f.y, N_f.x] Volume z x Volume y x Volume x
 * - f_T: [N_f.z, N_f.x, N_f.y] Transposed XY volume for contiguous j reads
 * - T:   Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R:   Source to Isocenter Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved>
__global__ void coneBeamProjectorKernel_SF(float* __restrict__ g, const int4 N_g, const float4 T_g,
                                           const float4 startVals_g, const float* __restrict__ f,
                                           const float* __restrict__ f_T, const int4 N_f, const float4 T_f,
                                           const float4 startVals_f, const float R, const float tau, const float rFOVsq,
                                           const float2* __restrict__ phis_trig) {
    // Map x->col(n), y->row_slab(m), z->angle(l) so warps share one view angle and coalesce output writes
    const int n = threadIdx.x + blockIdx.x * blockDim.x;
    const int m_base = (threadIdx.y + blockIdx.y * blockDim.y) * NUM_S;
    const int l = threadIdx.z + blockIdx.z * blockDim.z;
    if (l >= N_g.x || m_base >= N_g.y || n >= N_g.z) return;

    const float v0 = m_base * T_g.y + startVals_g.y;
    const float u = isCurved ? tanf(n * T_g.z + startVals_g.z) : (n * T_g.z + startVals_g.z);

    const float sin_phi = phis_trig[l].x;
    const float cos_phi = phis_trig[l].y;

    const float n_minus_half = isCurved ? ((float)n - 0.5f) : ((float)n - 0.5f + startVals_g.z / T_g.z);
    const float n_plus_half = isCurved ? ((float)n + 0.5f) : ((float)n + 0.5f + startVals_g.z / T_g.z);

    const float u0_over_Tu = isCurved ? (startVals_g.z / T_g.z) : 0.0f;
    const float one_over_Tu = isCurved ? (1.0f / T_g.z) : 0.0f;
    const float t_low = isCurved ? tanf(n_minus_half * T_g.z + startVals_g.z) : 0.0f;  // tan() of left/right edges
    const float t_high = isCurved ? tanf(n_plus_half * T_g.z + startVals_g.z) : 0.0f;
    const float denom_scale = isCurved ? 1.0f : T_g.z;

    const float Tz_over_Tv = T_f.z / T_g.y;
    const float dz = T_g.y / T_f.z;
    const float v0_over_Tv = startVals_g.y / T_g.y;
    const float xi_shift = -v0_over_Tv - ((float)m_base - 0.5f);  // shared offset shifting vertical projection coords
    const float z_source = 0.0f;                                  // Standard non-helical scan
    const float z0_over_Tz_plus_half = startVals_f.z / T_f.z + 0.5f;
    const float z_ind_offset = -z0_over_Tz_plus_half + z_source / T_f.z;
    const float zs0 = (v0 - 0.5f * T_g.y) / T_f.z;  // bottom edge slope of first detector row in NUM_S bundle
    const float zs_max = fmaf(float(NUM_S - 1), dz, zs0);

    const float sourcePos_x = isCurved ? (R * cos_phi + tau * sin_phi) : 0.0f;
    const float sourcePos_y = isCurved ? (R * sin_phi - tau * cos_phi) : 0.0f;
    const uint64 slice_stride = uint64(N_f.y) * uint64(N_f.x);

    float g_output[NUM_S] = {0.0f};
    const float ray_dir_y = u * cos_phi - sin_phi;
    const float ray_dir_x = u * sin_phi + cos_phi;  // negated X component of ray direction

    // Trace ray along dominant X/Y axis
    auto trace = [&](auto tag) {
        constexpr bool use_f = decltype(tag)::value;
        const float* vol = use_f ? f : f_T;
        const int n_outer = use_f ? N_f.y : N_f.x;
        const int n_inner = use_f ? N_f.x : N_f.y;
        const float T_outer = use_f ? T_f.y : T_f.x;
        const float T_inner = use_f ? T_f.x : T_f.y;
        const float s_outer = use_f ? startVals_f.y : startVals_f.x;
        const float s_inner = use_f ? startVals_f.x : startVals_f.y;
        // Half-voxel edge offsets for numerator (A: horizontal u) and denominator (B: source depth)
        const float A = (use_f ? fabsf(sin_phi) : fabsf(cos_phi)) * 0.5f * T_f.x;
        const float B = use_f ? (cos_phi * 0.5f * T_f.x * ((sin_phi < 0.0f) ? -1.0f : 1.0f))
                              : (sin_phi * 0.5f * T_f.x * ((cos_phi < 0.0f) ? 1.0f : -1.0f));
        const float d_num = use_f ? (-T_f.x * sin_phi) : (T_f.y * cos_phi);
        const float d_denom = -denom_scale * (use_f ? (T_f.x * cos_phi) : (T_f.y * sin_phi));
        const bool next_is_left = use_f ? (sin_phi >= 0.0f) : (cos_phi < 0.0f);

        const float s = (use_f ? (ray_dir_y > 0.0f) : (ray_dir_x >= 0.0f)) ? 1.0f : -1.0f;  // ray direction
        const float u_edge = u - s * 0.5f * T_g.z;                                          // edge corrdinate
        const float denom_edge = use_f ? (cos_phi * u_edge - sin_phi) : (sin_phi * u_edge + cos_phi);
        const float shiftConstant = (((R + s * B) * u_edge - s * A - tau) / denom_edge - s_inner) / T_inner;
        const float slopeConstant =
            (use_f ? (-sin_phi * u_edge - cos_phi) : (sin_phi - cos_phi * u_edge)) / (T_inner * denom_edge);

        const float step_factor = use_f ? ray_dir_y : -ray_dir_x;           // source-depth direction per outer +1 step
        const float z_dir_min = zs0 * step_factor;                          // z direction of first row in bundle
        const float z_dir_max = zs_max * step_factor;                       // z direction of last row in bundle
        const bool break_on_low = (z_dir_min < 0.0f && z_dir_max < 0.0f);   // border check
        const bool break_on_high = (z_dir_min > 0.0f && z_dir_max > 0.0f);  // border check

        const float r_fov = sqrtf(rFOVsq);
        const int outer_start = max(0, (int)floorf((-r_fov - s_outer) / T_outer));
        const int outer_end = min(n_outer, (int)ceilf((r_fov - s_outer) / T_outer) + 1);
        for (int outer = outer_start; outer < outer_end; outer++) {    // outer: dominant ray axis within rFOV
            const float outer_val = (float)outer * T_outer + s_outer;  // mm scale
            const float rem = rFOVsq - outer_val * outer_val;          // FOV border check
            if (rem < 0.0f) continue;

            const int inner = (int)ceilf(outer_val * slopeConstant + shiftConstant);  // opposite axis index
            const float inner_val = (float)inner * T_inner + s_inner;
            const float x = use_f ? inner_val : outer_val;
            const float y = use_f ? outer_val : inner_val;

            // By convexity of u^2, both endpoints inside guarantees all 3 voxels are inside rFOV
            const float in0_sq = inner_val * inner_val;
            const float in2 = inner_val + 2.0f * T_inner;
            const float in2_sq = in2 * in2;
            const bool all_in = (in0_sq <= rem && in2_sq <= rem);
            if (!all_in && in0_sq > rem && in2_sq > rem) {
                const float in1 = inner_val + T_inner;
                if (in1 * in1 > rem) continue;
            }

            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;  // depth from source to (x,y)
            float dist, v_phi_x_step;
            if constexpr (isCurved) {
                const float dx = sourcePos_x - x;
                const float dy = sourcePos_y - y;
                const float d2 = dx * dx + dy * dy;
                const float v_denom_inv = rsqrtf(d2);
                dist = d2 * v_denom_inv;  // Euclidean distance
                v_phi_x_step = Tz_over_Tv * v_denom_inv;
            } else {
                dist = R_minus_x_dot_theta;  // same depth for flat detector
                v_phi_x_step = Tz_over_Tv / R_minus_x_dot_theta;
            }

            const float k_base = fmaf(zs0, dist, z_ind_offset);  // start z-index of first row at dist
            const float dk = dz * dist;                          // z-slice step per +1 detector row
            const int k_min = (int)ceilf(k_base);
            const int k_max = (int)ceilf(fmaf(float(NUM_S - 1), dk, k_base));
            if (k_max + 2 < 0) {
                if (break_on_low) break;
                continue;
            }
            if (k_min >= N_f.z) {
                if (break_on_high) break;
                continue;
            }
            // Horizontal offset (num) and source depth (denom) of voxel inner's two edges
            const float num_low = tau - x * sin_phi + y * cos_phi - A;
            const float num_high = num_low + 2.0f * A;
            const float denom_low = (R_minus_x_dot_theta - B) * denom_scale;
            const float denom_high = (R_minus_x_dot_theta + B) * denom_scale;

            float hWeight_0, hWeight_1, hWeight_2;
            compute_hweights<isCurved>(num_low, num_high, denom_low, denom_high, d_num, d_denom, next_is_left, t_low,
                                       t_high, n_minus_half, n_plus_half, one_over_Tu, u0_over_Tu, hWeight_0, hWeight_1,
                                       hWeight_2);
            if (!all_in) {  // border check for 3 rays
                const float in1 = inner_val + T_inner;
                if (in0_sq > rem) hWeight_0 = 0.0f;
                if (in1 * in1 > rem) hWeight_1 = 0.0f;
                if (in2_sq > rem) hWeight_2 = 0.0f;
            }

            const uint64 row_off = uint64(outer) * uint64(n_inner);
#pragma unroll 4
            for (int ms = 0; ms < NUM_S; ms++) {  // perform weighted sum
                const int k = (int)ceilf(fmaf(float(ms), dk, k_base));
                const float xr = fmaf(float(k) - z_ind_offset, v_phi_x_step, xi_shift) - float(ms);
                const float vWeight_0 = fminf(xr, 1.0f);
                const float vWeight_1 = fmaxf(0.0f, fminf(v_phi_x_step, 1.0f - xr));
                const float vWeight_2 = fmaxf(0.0f, fminf(1.0f - xr - v_phi_x_step, 1.0f));

                float acc = 0.0f;
                if (k >= 0 && k < N_f.z && vWeight_0 > 0.0f)
                    acc = fmaf(vWeight_0,
                               load_g_3tap<false>(vol + uint64(k) * slice_stride + row_off, inner, n_inner, hWeight_0,
                                                  hWeight_1, hWeight_2),
                               acc);
                if (k + 1 >= 0 && k + 1 < N_f.z && vWeight_1 > 0.0f)
                    acc = fmaf(vWeight_1,
                               load_g_3tap<false>(vol + uint64(k + 1) * slice_stride + row_off, inner, n_inner,
                                                  hWeight_0, hWeight_1, hWeight_2),
                               acc);
                if (k + 2 >= 0 && k + 2 < N_f.z && vWeight_2 > 0.0f)
                    acc = fmaf(vWeight_2,
                               load_g_3tap<false>(vol + uint64(k + 2) * slice_stride + row_off, inner, n_inner,
                                                  hWeight_0, hWeight_1, hWeight_2),
                               acc);
                g_output[ms] += acc;
            }
        }
    };

    float ray_denom;
    if (fabsf(ray_dir_y) > fabsf(ray_dir_x)) {
        trace(std::true_type{});
        ray_denom = fabsf(ray_dir_y);
    } else {
        trace(std::false_type{});
        ray_denom = fabsf(ray_dir_x);
    }

    const float u_scale = T_f.x * sqrtf(1.0f + u * u) / ray_denom;
    const uint64 out_base = uint64(l) * uint64(N_g.z) * N_g.y + uint64(m_base) * N_g.z + n;
#pragma unroll
    for (int ms = 0; ms < NUM_S; ms++) {
        if (m_base + ms < N_g.y) {
            const float v = v0 + float(ms) * T_g.y;
            g[out_base + uint64(ms) * N_g.z] = u_scale * sqrtf(1.0f + v * v) * g_output[ms];
        }
    }
}

/**
 * FBCT forward projection kernel
 * Shapes:
 * - g:   [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f:   [N_f.z, N_f.y, N_f.x] Volume z x Volume y x Volume x
 * - f_T: [N_f.z, N_f.x, N_f.y] Transposed XY volume for contiguous j reads
 * - T:   Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R:   Source to Isocenter Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved, bool doWeight = false>
__global__ void fanBeamProjectorKernel_SF(float* __restrict__ g, const int4 N_g, const float4 T_g,
                                          const float4 startVals_g, const float* __restrict__ f,
                                          const float* __restrict__ f_T, const int4 N_f, const float4 T_f,
                                          const float4 startVals_f, const float R, const float tau, const float rFOVsq,
                                          const float2* __restrict__ phis_trig) {
    // Map x->col(n), y->row_slab(m), z->angle(l) so warps share one view angle and coalesce output writes
    const int n = threadIdx.x + blockIdx.x * blockDim.x;
    const int m_base = (threadIdx.y + blockIdx.y * blockDim.y) * NUM_S;
    const int l = threadIdx.z + blockIdx.z * blockDim.z;
    if (l >= N_g.x || m_base >= N_g.y || n >= N_g.z) return;

    const float u = isCurved ? tanf(n * T_g.z + startVals_g.z) : (n * T_g.z + startVals_g.z);

    const float sin_phi = phis_trig[l].x;
    const float cos_phi = phis_trig[l].y;

    const float n_minus_half = isCurved ? ((float)n - 0.5f) : ((float)n - 0.5f + startVals_g.z / T_g.z);
    const float n_plus_half = isCurved ? ((float)n + 0.5f) : ((float)n + 0.5f + startVals_g.z / T_g.z);

    const float u0_over_Tu = isCurved ? (startVals_g.z / T_g.z) : 0.0f;
    const float one_over_Tu = isCurved ? (1.0f / T_g.z) : 0.0f;
    const float t_low = isCurved ? tanf(n_minus_half * T_g.z + startVals_g.z) : 0.0f;  // tan() of left/right edges
    const float t_high = isCurved ? tanf(n_plus_half * T_g.z + startVals_g.z) : 0.0f;
    const float denom_scale = isCurved ? 1.0f : T_g.z;

    // parameters::volumeDefined guarantees offsetZ=0, T_g.y==T_f.z, N_g.y==N_f.z for FAN
    const uint64 slice_stride = uint64(N_f.y) * uint64(N_f.x);
    const bool full_aligned = (m_base + NUM_S <= N_f.z);
    float g_output[NUM_S] = {0.0f};
    const float ray_dir_y = u * cos_phi - sin_phi;
    const float ray_dir_x = u * sin_phi + cos_phi;  // negated X component of ray direction

    // Trace ray along dominant X/Y axis
    auto trace = [&](auto tag) {
        constexpr bool use_f = decltype(tag)::value;
        const float* vol = use_f ? f : f_T;
        const int n_outer = use_f ? N_f.y : N_f.x;
        const int n_inner = use_f ? N_f.x : N_f.y;
        const float T_outer = use_f ? T_f.y : T_f.x;
        const float T_inner = use_f ? T_f.x : T_f.y;
        const float s_outer = use_f ? startVals_f.y : startVals_f.x;
        const float s_inner = use_f ? startVals_f.x : startVals_f.y;
        // Half-voxel edge offsets for numerator (A: horizontal u) and denominator (B: source depth)
        const float A = (use_f ? fabsf(sin_phi) : fabsf(cos_phi)) * 0.5f * T_f.x;
        const float B = use_f ? (cos_phi * 0.5f * T_f.x * ((sin_phi < 0.0f) ? -1.0f : 1.0f))
                              : (sin_phi * 0.5f * T_f.x * ((cos_phi < 0.0f) ? 1.0f : -1.0f));
        const float d_num = use_f ? (-T_f.x * sin_phi) : (T_f.y * cos_phi);
        const float d_denom = -denom_scale * (use_f ? (T_f.x * cos_phi) : (T_f.y * sin_phi));
        const bool next_is_left = use_f ? (sin_phi >= 0.0f) : (cos_phi < 0.0f);

        const float s = (use_f ? (ray_dir_y > 0.0f) : (ray_dir_x >= 0.0f)) ? 1.0f : -1.0f;  // ray direction
        const float u_edge = u - s * 0.5f * T_g.z;                                          // edge coordinate
        const float denom_edge = use_f ? (cos_phi * u_edge - sin_phi) : (sin_phi * u_edge + cos_phi);
        const float shiftConstant = (((R + s * B) * u_edge - s * A - tau) / denom_edge - s_inner) / T_inner;
        const float slopeConstant =
            (use_f ? (-sin_phi * u_edge - cos_phi) : (sin_phi - cos_phi * u_edge)) / (T_inner * denom_edge);

        const float r_fov = sqrtf(rFOVsq);
        const int outer_start = max(0, (int)floorf((-r_fov - s_outer) / T_outer));
        const int outer_end = min(n_outer, (int)ceilf((r_fov - s_outer) / T_outer) + 1);
        for (int outer = outer_start; outer < outer_end; outer++) {    // outer: dominant ray axis within rFOV
            const float outer_val = (float)outer * T_outer + s_outer;  // mm scale
            const float rem = rFOVsq - outer_val * outer_val;          // FOV border check
            if (rem < 0.0f) continue;

            const int inner = (int)ceilf(outer_val * slopeConstant + shiftConstant);  // opposite axis index
            const float inner_val = (float)inner * T_inner + s_inner;
            const float x = use_f ? inner_val : outer_val;
            const float y = use_f ? outer_val : inner_val;

            // By convexity of u^2, both endpoints inside guarantees all 3 voxels are inside rFOV
            const float in0_sq = inner_val * inner_val;
            const float in2 = inner_val + 2.0f * T_inner;
            const float in2_sq = in2 * in2;
            const bool all_in = (in0_sq <= rem && in2_sq <= rem);
            if (!all_in && in0_sq > rem && in2_sq > rem) {
                const float in1 = inner_val + T_inner;
                if (in1 * in1 > rem) continue;
            }

            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;  // depth from source to (x,y)
            // Horizontal offset (num) and source depth (denom) of voxel inner's two edges
            const float num_low = tau - x * sin_phi + y * cos_phi - A;
            const float num_high = num_low + 2.0f * A;
            const float denom_low = (R_minus_x_dot_theta - B) * denom_scale;
            const float denom_high = (R_minus_x_dot_theta + B) * denom_scale;

            float hWeight_0, hWeight_1, hWeight_2;
            compute_hweights<isCurved>(num_low, num_high, denom_low, denom_high, d_num, d_denom, next_is_left, t_low,
                                       t_high, n_minus_half, n_plus_half, one_over_Tu, u0_over_Tu, hWeight_0, hWeight_1,
                                       hWeight_2);
            if constexpr (doWeight) {
                const float d_depth = use_f ? (-T_f.x * cos_phi) : (-T_f.y * sin_phi);
                hWeight_0 = __fdividef(hWeight_0, R_minus_x_dot_theta);
                hWeight_1 = __fdividef(hWeight_1, R_minus_x_dot_theta + d_depth);
                hWeight_2 = __fdividef(hWeight_2, R_minus_x_dot_theta + 2.0f * d_depth);
            }

            bool valid_0 = (inner >= 0 && inner < n_inner);
            bool valid_1 = (inner + 1 >= 0 && inner + 1 < n_inner);
            bool valid_2 = (inner + 2 >= 0 && inner + 2 < n_inner);
            if (!all_in) {  // border check for 3 rays
                const float in1 = inner_val + T_inner;
                valid_0 = valid_0 && (in0_sq <= rem);
                valid_1 = valid_1 && (in1 * in1 <= rem);
                valid_2 = valid_2 && (in2_sq <= rem);
            }
            const float* p = vol + uint64(m_base) * slice_stride + uint64(outer) * uint64(n_inner) + inner;
            if (full_aligned) {
#pragma unroll
                for (int ms = 0; ms < NUM_S; ms++, p += slice_stride) {  // perform weighted sum
                    g_output[ms] +=
                        load_g_3tap_pre<false>(p, 0, 1, 2, valid_0, valid_1, valid_2, hWeight_0, hWeight_1, hWeight_2);
                }
            } else {
                const int z_end = min(NUM_S, N_f.z - m_base);
#pragma unroll 1
                for (int ms = 0; ms < z_end; ms++, p += slice_stride) {
                    g_output[ms] +=
                        load_g_3tap_pre<false>(p, 0, 1, 2, valid_0, valid_1, valid_2, hWeight_0, hWeight_1, hWeight_2);
                }
            }
        }
    };

    float ray_denom;
    if (fabsf(ray_dir_y) > fabsf(ray_dir_x)) {
        trace(std::true_type{});
        ray_denom = fabsf(ray_dir_y);
    } else {
        trace(std::false_type{});
        ray_denom = fabsf(ray_dir_x);
    }

    const uint64 out_base = uint64(l) * uint64(N_g.z) * N_g.y + uint64(m_base) * N_g.z + n;
    const float u_scale = (doWeight ? R : 1.0f) * T_f.x * sqrtf(1.0f + u * u) / ray_denom;
#pragma unroll
    for (int ms = 0; ms < NUM_S; ms++) {
        if (m_base + ms < N_g.y) g[out_base + uint64(ms) * N_g.z] = u_scale * g_output[ms];
    }
}

/**
 * PBCT forward projection kernel
 * Shapes:
 * - g:   [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f:   [N_f.z, N_f.y, N_f.x] Volume z x Volume y x Volume x
 * - f_T: [N_f.z, N_f.x, N_f.y] Transposed XY volume for contiguous j reads
 * - T:   Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - rFOVsq: Radius of the field of view squared
 **/
__global__ void parallelBeamProjectorKernel_SF(float* __restrict__ g, const int4 N_g, const float4 T_g,
                                               const float4 startVals_g, const float* __restrict__ f,
                                               const float* __restrict__ f_T, const int4 N_f, const float4 T_f,
                                               const float4 startVals_f, const float rFOVsq,
                                               const float2* __restrict__ phis_trig) {
    // Map x->col(n), y->slice_slab(m), z->angle(l) so warps share one view angle and coalesce output writes
    const int n = threadIdx.x + blockIdx.x * blockDim.x;
    const int m_base = (threadIdx.y + blockIdx.y * blockDim.y) * NUM_S;
    const int l = threadIdx.z + blockIdx.z * blockDim.z;
    if (l >= N_g.x || m_base >= N_g.y || n >= N_g.z) return;
    if (m_base >= N_f.z) {
#pragma unroll
        for (int ms = 0; ms < NUM_S; ms++) {
            if (m_base + ms < N_g.y) g[uint64(l) * uint64(N_g.z) * N_g.y + uint64(m_base + ms) * N_g.z + n] = 0.0f;
        }
        return;
    }

    const float sin_phi = phis_trig[l].x;
    const float cos_phi = phis_trig[l].y;

    const float n_minus_half = (float)n - 0.5f;
    const float n_plus_half = (float)n + 0.5f;
    const float u_scale = T_f.x / fmaxf(fabsf(cos_phi), fabsf(sin_phi));
    const float C = T_f.x * T_f.x / (2.0f * T_g.z * u_scale);

    const float ds_ind_di = -T_f.x * sin_phi / T_g.z;
    const float ds_ind_dj = T_f.y * cos_phi / T_g.z;
    const float s_ind_offset = (startVals_f.y * cos_phi - startVals_f.x * sin_phi - startVals_g.z) / T_g.z;
    const uint64 slice_stride = uint64(N_f.y) * uint64(N_f.x);
    const bool full_aligned = (m_base + NUM_S <= N_f.z);

    float g_output[NUM_S] = {0.0f};

    // Trace ray along dominant X/Y axis
    auto trace = [&](auto tag) {
        constexpr bool use_f = decltype(tag)::value;
        const float* vol = use_f ? f : f_T;
        const int n_outer = use_f ? N_f.y : N_f.x;
        const int n_inner = use_f ? N_f.x : N_f.y;
        const float T_outer = use_f ? T_f.y : T_f.x;
        const float T_inner = use_f ? T_f.x : T_f.y;
        const float s_outer = use_f ? startVals_f.y : startVals_f.x;
        const float s_inner = use_f ? startVals_f.x : startVals_f.y;
        const float ds_outer = use_f ? ds_ind_dj : ds_ind_di;
        const float ds_inner = use_f ? ds_ind_di : ds_ind_dj;
        const float ds_inner_inv = __fdividef(1.0f, ds_inner);
        const float shiftConstant = ((ds_inner > 0.0f) ? (n_minus_half - C) : (n_plus_half + C)) * ds_inner_inv;

        const float r_fov = sqrtf(rFOVsq);
        const int outer_start = max(0, (int)floorf((-r_fov - s_outer) / T_outer));
        const int outer_end = min(n_outer, (int)ceilf((r_fov - s_outer) / T_outer) + 1);
        for (int outer = outer_start; outer < outer_end; outer++) {    // outer: dominant ray axis within rFOV
            const float outer_val = (float)outer * T_outer + s_outer;  // mm scale
            const float rem = rFOVsq - outer_val * outer_val;          // FOV border check
            if (rem < 0.0f) continue;

            const float s_ind_base = (float)outer * ds_outer + s_ind_offset;
            const int inner = (int)ceilf(shiftConstant - s_ind_base * ds_inner_inv);  // opposite axis index
            const float s0 = s_ind_base + (float)inner * ds_inner;
            const float inner_val = (float)inner * T_inner + s_inner;

            // By convexity of u^2, both endpoints inside guarantees all 3 voxels are inside rFOV
            const float in0_sq = inner_val * inner_val;
            const float in2 = inner_val + 2.0f * T_inner;
            const float in2_sq = in2 * in2;
            const bool all_in = (in0_sq <= rem && in2_sq <= rem);
            if (!all_in && in0_sq > rem && in2_sq > rem) {
                const float in1 = inner_val + T_inner;
                if (in1 * in1 > rem) continue;
            }

            const float hWeight_0 = fmaxf(0.0f, fminf(n_plus_half, s0 + C) - fmaxf(n_minus_half, s0 - C));
            const float s1 = s0 + ds_inner;
            const float hWeight_1 = fmaxf(0.0f, fminf(n_plus_half, s1 + C) - fmaxf(n_minus_half, s1 - C));
            const float s2 = s0 + 2.0f * ds_inner;
            const float hWeight_2 = fmaxf(0.0f, fminf(n_plus_half, s2 + C) - fmaxf(n_minus_half, s2 - C));

            bool valid_0 = (inner >= 0 && inner < n_inner);
            bool valid_1 = (inner + 1 >= 0 && inner + 1 < n_inner);
            bool valid_2 = (inner + 2 >= 0 && inner + 2 < n_inner);
            if (!all_in) {  // border check for 3 rays
                const float in1 = inner_val + T_inner;
                valid_0 = valid_0 && (in0_sq <= rem);
                valid_1 = valid_1 && (in1 * in1 <= rem);
                valid_2 = valid_2 && (in2_sq <= rem);
            }
            const float* p = vol + uint64(m_base) * slice_stride + uint64(outer) * uint64(n_inner) + inner;
            if (full_aligned) {
#pragma unroll 4
                for (int ms = 0; ms < NUM_S; ms++, p += slice_stride) {  // perform weighted sum
                    g_output[ms] +=
                        load_g_3tap_pre<false>(p, 0, 1, 2, valid_0, valid_1, valid_2, hWeight_0, hWeight_1, hWeight_2);
                }
            } else {
                const int z_end = min(NUM_S, N_f.z - m_base);
#pragma unroll 1
                for (int ms = 0; ms < z_end; ms++, p += slice_stride) {
                    g_output[ms] +=
                        load_g_3tap_pre<false>(p, 0, 1, 2, valid_0, valid_1, valid_2, hWeight_0, hWeight_1, hWeight_2);
                }
            }
        }
    };

    if (fabsf(cos_phi) > fabsf(sin_phi))
        trace(std::false_type{});
    else
        trace(std::true_type{});

    const uint64 out_base = uint64(l) * uint64(N_g.z) * N_g.y + uint64(m_base) * N_g.z + n;
#pragma unroll
    for (int ms = 0; ms < NUM_S; ms++) {
        if (m_base + ms < N_g.y) g[out_base + uint64(ms) * N_g.z] = u_scale * g_output[ms];
    }
}

/**
 * Batched XY transpose kernel for contiguous 3-tap __ldg access along both axes
 * - in:  [N_z, N_y, N_x]
 * - out: [N_z, N_x, N_y]
 **/
__global__ void transposeXYKernel(float* __restrict__ out, const float* __restrict__ in, int N_x, int N_y, int N_z) {
    __shared__ float tile[32][33];
    const int z = blockIdx.z;
    if (z >= N_z) return;

    const uint64 slice_stride = uint64(N_x) * uint64(N_y);
    const float* in_slice = in + uint64(z) * slice_stride;
    float* out_slice = out + uint64(z) * slice_stride;

    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        if (x < N_x && (y + k) < N_y) tile[threadIdx.y + k][threadIdx.x] = __ldg(in_slice + uint64(y + k) * N_x + x);
    }
    __syncthreads();

    x = blockIdx.y * 32 + threadIdx.x;  // transposed x -> original y
    y = blockIdx.x * 32 + threadIdx.y;  // transposed y -> original x
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
        if (x < N_y && (y + k) < N_x) out_slice[uint64(y + k) * N_y + x] = tile[threadIdx.x][threadIdx.y + k];
    }
}

bool launchProject_SF(float* g, const float* f, const int4& N_g, const float4& T_g, const float4& startVals_g,
                      const int4& N_f, const float4& T_f, const float4& startVals_f, const parameters* params,
                      float rFOVsq, const float2* dev_phis_trig, bool doWeight) {
    const size_t vol_bytes = size_t(N_f.x) * size_t(N_f.y) * size_t(N_f.z) * sizeof(float);
    float* f_T = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(vol_bytes);
    if (f_T == nullptr) return false;

    dim3 tBlock(32, 8, 1);
    dim3 tGrid((N_f.x + 31) / 32, (N_f.y + 31) / 32, N_f.z);
    transposeXYKernel<<<tGrid, tBlock>>>(f_T, f, N_f.x, N_f.y, N_f.z);

    dim3 dimBlock(8, 1, 32);
    dim3 dimGrid((N_g.z + dimBlock.x - 1) / dimBlock.x, (N_g.y + NUM_S - 1) / NUM_S,
                 (N_g.x + dimBlock.z - 1) / dimBlock.z);
    const bool isCurved = (params->detectorType != parameters::FLAT);
    bool valid = true;

    if (params->geometry == parameters::PARALLEL) {
        parallelBeamProjectorKernel_SF<<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, f_T, N_f, T_f, startVals_f,
                                                              rFOVsq, dev_phis_trig);
    } else if (params->geometry == parameters::FAN) {
        auto launchFan = [&](auto c_tag, auto w_tag) {
            fanBeamProjectorKernel_SF<c_tag.value, w_tag.value>
                <<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, f_T, N_f, T_f, startVals_f, params->sod,
                                        params->tau, rFOVsq, dev_phis_trig);
        };
        auto dispatchW = [&](auto c_tag) {
            if (doWeight)
                launchFan(c_tag, std::true_type{});
            else
                launchFan(c_tag, std::false_type{});
        };
        if (isCurved)
            dispatchW(std::true_type{});
        else
            dispatchW(std::false_type{});
    } else if (params->geometry == parameters::CONE) {
        if (isCurved)
            coneBeamProjectorKernel_SF<true><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, f_T, N_f, T_f,
                                                                    startVals_f, params->sod, params->tau, rFOVsq,
                                                                    dev_phis_trig);
        else
            coneBeamProjectorKernel_SF<false><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, f_T, N_f, T_f,
                                                                     startVals_f, params->sod, params->tau, rFOVsq,
                                                                     dev_phis_trig);
    } else {
        valid = false;
    }

    c10::cuda::CUDACachingAllocator::raw_delete(f_T);
    return valid;
}
