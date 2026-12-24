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

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/cuda_utils.h"
#include "../include/projectors_SF.cuh"
#include "cuda_runtime.h"

template <bool isCurved>
__device__ __forceinline__ void compute_hweights(float num_low, float num_high, float denom_low, float denom_high,
                                                 float d_num, float d_denom, bool next_below, float t_low, float t_high,
                                                 float n_minus_half, float n_plus_half, float one_over_Tu,
                                                 float u0_over_Tu, float& hWeight_0, float& hWeight_1,
                                                 float& hWeight_2) {
    if constexpr (!isCurved) {
        hWeight_0 = fmaxf(0.0f, fminf(num_high / denom_high, n_plus_half) - fmaxf(num_low / denom_low, n_minus_half));
        hWeight_1 = fmaxf(0.0f, fminf((num_high + d_num) / (denom_high + d_denom), n_plus_half) -
                                    fmaxf((num_low + d_num) / (denom_low + d_denom), n_minus_half));
    } else {
        const float r_low = num_low / denom_low;
        const float r_high = num_high / denom_high;
        if (r_low <= t_low && r_high >= t_high) {
            hWeight_0 = 1.0f;
            hWeight_1 = 0.0f;
            hWeight_2 = 0.0f;
            return;
        }
        const float u_low = (r_low <= t_low)    ? n_minus_half
                            : (r_low >= t_high) ? n_plus_half
                                                : atanf(r_low) * one_over_Tu - u0_over_Tu;
        const float u_high = (r_high <= t_low)    ? n_minus_half
                             : (r_high >= t_high) ? n_plus_half
                                                  : atanf(r_high) * one_over_Tu - u0_over_Tu;
        hWeight_0 = fmaxf(0.0f, u_high - u_low);

        const float r_next =
            ((next_below ? num_low : num_high) + d_num) / ((next_below ? denom_low : denom_high) + d_denom);
        if (next_below) {
            if (r_low <= t_low || r_next >= t_high) {
                hWeight_1 = 0.0f;
            } else {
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
    hWeight_2 = fmaxf(0.0f, 1.0f - hWeight_1 - hWeight_0);
}

/**
 * CBCT forward projection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved>
__global__ void coneBeamProjectorKernel_SF(float* g, const int4 N_g, const float4 T_g, const float4 startVals_g,
                                           cudaTextureObject_t f, const int4 N_f, const float4 T_f,
                                           const float4 startVals_f, const float R, const float D, const float tau,
                                           const float rFOVsq, const float2* __restrict__ phis_trig, bool accum) {
    const int l = threadIdx.x + blockIdx.x * blockDim.x;
    const int m = threadIdx.y + blockIdx.y * blockDim.y;
    const int n = threadIdx.z + blockIdx.z * blockDim.z;
    if (l >= N_g.x || m >= N_g.y || n >= N_g.z) return;

    const float v = m * T_g.y + startVals_g.y;
    const float u = isCurved ? tanf(n * T_g.z + startVals_g.z) : (n * T_g.z + startVals_g.z);

    const float sin_phi = phis_trig[l].x;
    const float cos_phi = phis_trig[l].y;

    const float n_minus_half = isCurved ? ((float)n - 0.5f) : ((float)n - 0.5f + startVals_g.z / T_g.z);
    const float n_plus_half = isCurved ? ((float)n + 0.5f) : ((float)n + 0.5f + startVals_g.z / T_g.z);
    const float m_minus_half = (float)m - 0.5f;
    const float m_plus_half = (float)m + 0.5f;

    const float u0_over_Tu = isCurved ? (startVals_g.z / T_g.z) : 0.0f;
    const float one_over_Tu = isCurved ? (1.0f / T_g.z) : 0.0f;
    const float t_low = isCurved ? tanf(n_minus_half * T_g.z + startVals_g.z) : 0.0f;
    const float t_high = isCurved ? tanf(n_plus_half * T_g.z + startVals_g.z) : 0.0f;
    const float denom_scale = isCurved ? 1.0f : T_g.z;

    const float Tz_over_Tv = T_f.z / T_g.y;
    const float v0_over_Tv = startVals_g.y / T_g.y;
    const float z_source = 0.0f;  // Standard non-helical scan
    const float z0_over_Tz_plus_half = startVals_f.z / T_f.z + 0.5f;
    const float z_ind_offset = -z0_over_Tz_plus_half + z_source / T_f.z;
    const float z_ind_slope = (v - 0.5f * T_g.y) / T_f.z;

    const float sourcePos_x = isCurved ? (R * cos_phi + tau * sin_phi) : 0.0f;
    const float sourcePos_y = isCurved ? (R * sin_phi - tau * cos_phi) : 0.0f;

    float g_output = 0.0f;
    float ray_denom;

    if (fabsf(u * cos_phi - sin_phi) > fabsf(u * sin_phi + cos_phi)) {
        const float A_x = fabsf(sin_phi) * 0.5f * T_f.x;
        const float B_x = cos_phi * 0.5f * T_f.x * ((sin_phi < 0.0f) ? -1.0f : 1.0f);
        const float Tx_sin = T_f.x * sin_phi;
        const float Tx_cos = denom_scale * T_f.x * cos_phi;

        float shiftConstant, slopeConstant;
        if (u * cos_phi - sin_phi > 0.0f) {
            shiftConstant = (((R + B_x) * (u - 0.5f * T_g.z) - A_x - tau) / (cos_phi * (u - 0.5f * T_g.z) - sin_phi) -
                             startVals_f.x) /
                            T_f.x;
            slopeConstant =
                (-sin_phi * (u - 0.5f * T_g.z) - cos_phi) / (T_f.x * (cos_phi * (u - 0.5f * T_g.z) - sin_phi));
        } else {
            shiftConstant = (((R - B_x) * (u + 0.5f * T_g.z) + A_x - tau) / (cos_phi * (u + 0.5f * T_g.z) - sin_phi) -
                             startVals_f.x) /
                            T_f.x;
            slopeConstant =
                (sin_phi * (u + 0.5f * T_g.z) + cos_phi) / (T_f.x * (-cos_phi * (u + 0.5f * T_g.z) + sin_phi));
        }

        const float z_step_dir = z_ind_slope * (u * cos_phi - sin_phi);
        for (int j = 0; j < N_f.y; j++) {
            const float y = (float)j * T_f.y + startVals_f.y;
            const int i = (int)ceilf(y * slopeConstant + shiftConstant);
            const float x = (float)i * T_f.x + startVals_f.x;

            if (x * x + y * y > rFOVsq) continue;

            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
            float v_phi_x_step;
            int k;
            if constexpr (isCurved) {
                const float v_denom_inv =
                    rsqrtf((sourcePos_x - x) * (sourcePos_x - x) + (sourcePos_y - y) * (sourcePos_y - y));
                k = (int)ceilf(z_ind_slope / v_denom_inv + z_ind_offset);
                v_phi_x_step = Tz_over_Tv * v_denom_inv;
            } else {
                k = (int)ceilf(z_ind_slope * R_minus_x_dot_theta + z_ind_offset);
                v_phi_x_step = T_f.z / (T_g.y * R_minus_x_dot_theta);
            }

            // Check boundary
            if (k + 2 < 0) {
                if (z_step_dir < 0.0f)
                    break;
                else
                    continue;
            }
            if (k >= N_f.z) {
                if (z_step_dir > 0.0f)
                    break;
                else
                    continue;
            }

            const float num_low = tau - x * sin_phi + y * cos_phi - A_x;
            const float num_high = num_low + 2.0f * A_x;
            const float denom_low = (R_minus_x_dot_theta - B_x) * denom_scale;
            const float denom_high = (R_minus_x_dot_theta + B_x) * denom_scale;

            float hWeight_0, hWeight_1, hWeight_2;
            compute_hweights<isCurved>(num_low, num_high, denom_low, denom_high, -Tx_sin, -Tx_cos, sin_phi >= 0.0f,
                                       t_low, t_high, n_minus_half, n_plus_half, one_over_Tu, u0_over_Tu, hWeight_0,
                                       hWeight_1, hWeight_2);

            const float xi_high = ((float)k - z_ind_offset) * v_phi_x_step - v0_over_Tv;
            const float vWeight_0 = (fminf(xi_high - m_minus_half, 1.0f)) * ((k >= 0) ? 1.0f : 0.0f);
            const float vWeight_1 =
                fmaxf(0.0f, fminf(v_phi_x_step, m_plus_half - xi_high)) * ((k >= -1 && k + 1 < N_f.z) ? 1.0f : 0.0f);
            const float vWeight_2 =
                fmaxf(0.0f, fminf(m_plus_half - xi_high - v_phi_x_step, 1.0f)) * ((k + 2 < N_f.z) ? 1.0f : 0.0f);

            const float hSum = hWeight_0 + hWeight_1;
            const float vSum = vWeight_0 + vWeight_1;
            const float x_12 = float(i) + 0.5f + ((hSum > 0.0f) ? (hWeight_1 / hSum) : 0.0f);
            const float z_12 = float(k) + 0.5f + ((vSum > 0.0f) ? (vWeight_1 / vSum) : 0.0f);

            // tex3D order: (X, Y, Z)
            g_output += (tex3D<float>(f, x_12, float(j) + 0.5f, z_12) * vSum +
                         tex3D<float>(f, x_12, float(j) + 0.5f, float(k + 2) + 0.5f) * vWeight_2) *
                            hSum +
                        (tex3D<float>(f, float(i + 2) + 0.5f, float(j) + 0.5f, z_12) * vSum +
                         tex3D<float>(f, float(i + 2) + 0.5f, float(j) + 0.5f, float(k + 2) + 0.5f) * vWeight_2) *
                            hWeight_2;
        }
        ray_denom = fabsf(u * cos_phi - sin_phi);
    } else {
        const float A_y = fabsf(cos_phi) * 0.5f * T_f.x;
        const float B_y = sin_phi * 0.5f * T_f.x * ((cos_phi < 0.0f) ? 1.0f : -1.0f);
        const float Ty_cos = T_f.y * cos_phi;
        const float Ty_sin = denom_scale * T_f.y * sin_phi;

        float shiftConstant, slopeConstant;
        if (u * sin_phi + cos_phi >= 0.0f) {
            shiftConstant = (((R + B_y) * (u - 0.5f * T_g.z) - A_y - tau) / (sin_phi * (u - 0.5f * T_g.z) + cos_phi) -
                             startVals_f.y) /
                            T_f.y;
            slopeConstant =
                (sin_phi - cos_phi * (u - 0.5f * T_g.z)) / (T_f.y * (sin_phi * (u - 0.5f * T_g.z) + cos_phi));
        } else {
            shiftConstant = (((R - B_y) * (u + 0.5f * T_g.z) + A_y - tau) / (cos_phi + sin_phi * (u + 0.5f * T_g.z)) -
                             startVals_f.y) /
                            T_f.y;
            slopeConstant =
                (sin_phi - cos_phi * (u + 0.5f * T_g.z)) / (T_f.y * (cos_phi + sin_phi * (u + 0.5f * T_g.z)));
        }

        const float z_step_dir = -z_ind_slope * (u * sin_phi + cos_phi);
        for (int i = 0; i < N_f.x; i++) {
            const float x = (float)i * T_f.x + startVals_f.x;
            const int j = (int)ceilf(x * slopeConstant + shiftConstant);
            const float y = (float)j * T_f.y + startVals_f.y;

            if (x * x + y * y > rFOVsq) continue;

            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
            float v_phi_x_step;
            int k;
            if constexpr (isCurved) {
                const float v_denom_inv =
                    rsqrtf((sourcePos_x - x) * (sourcePos_x - x) + (sourcePos_y - y) * (sourcePos_y - y));
                k = (int)ceilf(z_ind_slope / v_denom_inv + z_ind_offset);
                v_phi_x_step = Tz_over_Tv * v_denom_inv;
            } else {
                k = (int)ceilf(z_ind_slope * R_minus_x_dot_theta + z_ind_offset);
                v_phi_x_step = T_f.z / (T_g.y * R_minus_x_dot_theta);
            }

            if (k + 2 < 0) {
                if (z_step_dir < 0.0f)
                    break;
                else
                    continue;
            }
            if (k >= N_f.z) {
                if (z_step_dir > 0.0f)
                    break;
                else
                    continue;
            }

            const float num_low = tau - x * sin_phi + y * cos_phi - A_y;
            const float num_high = num_low + 2.0f * A_y;
            const float denom_low = (R_minus_x_dot_theta - B_y) * denom_scale;
            const float denom_high = (R_minus_x_dot_theta + B_y) * denom_scale;

            float hWeight_0, hWeight_1, hWeight_2;
            compute_hweights<isCurved>(num_low, num_high, denom_low, denom_high, Ty_cos, -Ty_sin, cos_phi < 0.0f, t_low,
                                       t_high, n_minus_half, n_plus_half, one_over_Tu, u0_over_Tu, hWeight_0, hWeight_1,
                                       hWeight_2);

            const float xi_high = ((float)k - z_ind_offset) * v_phi_x_step - v0_over_Tv;
            const float vWeight_0 = (fminf(xi_high - m_minus_half, 1.0f)) * ((k >= 0) ? 1.0f : 0.0f);
            const float vWeight_1 =
                fmaxf(0.0f, fminf(v_phi_x_step, m_plus_half - xi_high)) * ((k >= -1 && k + 1 < N_f.z) ? 1.0f : 0.0f);
            const float vWeight_2 =
                fmaxf(0.0f, fminf(m_plus_half - xi_high - v_phi_x_step, 1.0f)) * ((k + 2 < N_f.z) ? 1.0f : 0.0f);

            const float hSum = hWeight_0 + hWeight_1;
            const float vSum = vWeight_0 + vWeight_1;
            const float y_12 = float(j) + 0.5f + ((hSum > 0.0f) ? (hWeight_1 / hSum) : 0.0f);
            const float z_12 = float(k) + 0.5f + ((vSum > 0.0f) ? (vWeight_1 / vSum) : 0.0f);

            // tex3D order: (X, Y, Z)
            g_output += (tex3D<float>(f, float(i) + 0.5f, y_12, z_12) * vSum +
                         tex3D<float>(f, float(i) + 0.5f, y_12, float(k + 2) + 0.5f) * vWeight_2) *
                            hSum +
                        (tex3D<float>(f, float(i) + 0.5f, float(j + 2) + 0.5f, z_12) * vSum +
                         tex3D<float>(f, float(i) + 0.5f, float(j + 2) + 0.5f, float(k + 2) + 0.5f) * vWeight_2) *
                            hWeight_2;
        }
        ray_denom = fabsf(u * sin_phi + cos_phi);
    }

    const uint64 out_idx = uint64(l) * uint64(N_g.z) * N_g.y + uint64(m) * N_g.z + n;
    const float scalar = T_f.x * sqrtf((1.0f + u * u) * (1.0f + v * v)) / ray_denom;
    if (accum)
        g[out_idx] += scalar * g_output;
    else
        g[out_idx] = scalar * g_output;
}

/**
 * FBCT forward projection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved>
__global__ void fanBeamProjectorKernel_SF(float* g, int4 N_g, float4 T_g, float4 startVals_g, cudaTextureObject_t f,
                                          int4 N_f, float4 T_f, float4 startVals_f, float R, float D, float tau,
                                          float rFOVsq, const float2* __restrict__ phis_trig, bool accum) {
    const int l = threadIdx.x + blockIdx.x * blockDim.x;
    const int m = threadIdx.y + blockIdx.y * blockDim.y;
    const int n = threadIdx.z + blockIdx.z * blockDim.z;
    if (l >= N_g.x || m >= N_g.y || n >= N_g.z) return;

    const float v = m * T_g.y + startVals_g.y;
    const float u = isCurved ? tanf(n * T_g.z + startVals_g.z) : (n * T_g.z + startVals_g.z);

    const float sin_phi = phis_trig[l].x;
    const float cos_phi = phis_trig[l].y;

    const float n_minus_half = isCurved ? ((float)n - 0.5f) : ((float)n - 0.5f + startVals_g.z / T_g.z);
    const float n_plus_half = isCurved ? ((float)n + 0.5f) : ((float)n + 0.5f + startVals_g.z / T_g.z);

    const float u0_over_Tu = isCurved ? (startVals_g.z / T_g.z) : 0.0f;
    const float one_over_Tu = isCurved ? (1.0f / T_g.z) : 0.0f;
    const float t_low = isCurved ? tanf(n_minus_half * T_g.z + startVals_g.z) : 0.0f;
    const float t_high = isCurved ? tanf(n_plus_half * T_g.z + startVals_g.z) : 0.0f;
    const float denom_scale = isCurved ? 1.0f : T_g.z;

    const int iz = int(floorf(0.5f + (v - startVals_f.z) / T_f.z));
    if (iz < 0 || iz >= N_f.z) {
        if (!accum) g[uint64(l) * uint64(N_g.z) * N_g.y + uint64(m) * N_g.z + n] = 0.0f;
        return;
    }

    float g_output = 0.0f;
    float ray_denom;

    if (fabsf(u * cos_phi - sin_phi) > fabsf(u * sin_phi + cos_phi)) {
        const float A_x = fabsf(sin_phi) * 0.5f * T_f.x;
        const float B_x = cos_phi * 0.5f * T_f.x * ((sin_phi < 0.0f) ? -1.0f : 1.0f);
        const float Tx_sin = T_f.x * sin_phi;
        const float Tx_cos = denom_scale * T_f.x * cos_phi;

        float shiftConstant, slopeConstant;
        if (u * cos_phi - sin_phi > 0.0f) {
            shiftConstant = (((R + B_x) * (u - 0.5f * T_g.z) - A_x - tau) / (cos_phi * (u - 0.5f * T_g.z) - sin_phi) -
                             startVals_f.x) /
                            T_f.x;
            slopeConstant =
                (-sin_phi * (u - 0.5f * T_g.z) - cos_phi) / (T_f.x * (cos_phi * (u - 0.5f * T_g.z) - sin_phi));
        } else {
            shiftConstant = (((R - B_x) * (u + 0.5f * T_g.z) + A_x - tau) / (cos_phi * (u + 0.5f * T_g.z) - sin_phi) -
                             startVals_f.x) /
                            T_f.x;
            slopeConstant =
                (sin_phi * (u + 0.5f * T_g.z) + cos_phi) / (T_f.x * (-cos_phi * (u + 0.5f * T_g.z) + sin_phi));
        }

        for (int j = 0; j < N_f.y; j++) {
            const float y = (float)j * T_f.y + startVals_f.y;
            const int i = (int)ceilf(y * slopeConstant + shiftConstant);
            const float x = (float)i * T_f.x + startVals_f.x;

            if (x * x + y * y > rFOVsq) continue;

            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
            const float num_low = tau - x * sin_phi + y * cos_phi - A_x;
            const float num_high = num_low + 2.0f * A_x;
            const float denom_low = (R_minus_x_dot_theta - B_x) * denom_scale;
            const float denom_high = (R_minus_x_dot_theta + B_x) * denom_scale;

            float hWeight_0, hWeight_1, hWeight_2;
            compute_hweights<isCurved>(num_low, num_high, denom_low, denom_high, -Tx_sin, -Tx_cos, sin_phi >= 0.0f,
                                       t_low, t_high, n_minus_half, n_plus_half, one_over_Tu, u0_over_Tu, hWeight_0,
                                       hWeight_1, hWeight_2);

            // tex2DLayered order: (X, Y, layer=Z)
            const float hSum = hWeight_0 + hWeight_1;
            const float x_12 = float(i) + 0.5f + ((hSum > 0.0f) ? (hWeight_1 / hSum) : 0.0f);
            g_output += tex2DLayered<float>(f, x_12, float(j) + 0.5f, iz) * hSum +
                        tex2DLayered<float>(f, float(i + 2) + 0.5f, float(j) + 0.5f, iz) * hWeight_2;
        }
        ray_denom = fabsf(u * cos_phi - sin_phi);
    } else {
        const float A_y = fabsf(cos_phi) * 0.5f * T_f.x;
        const float B_y = sin_phi * 0.5f * T_f.x * ((cos_phi < 0.0f) ? 1.0f : -1.0f);
        const float Ty_cos = T_f.y * cos_phi;
        const float Ty_sin = denom_scale * T_f.y * sin_phi;

        float shiftConstant, slopeConstant;
        if (u * sin_phi + cos_phi >= 0.0f) {
            shiftConstant = (((R + B_y) * (u - 0.5f * T_g.z) - A_y - tau) / (sin_phi * (u - 0.5f * T_g.z) + cos_phi) -
                             startVals_f.y) /
                            T_f.y;
            slopeConstant =
                (sin_phi - cos_phi * (u - 0.5f * T_g.z)) / (T_f.y * (sin_phi * (u - 0.5f * T_g.z) + cos_phi));
        } else {
            shiftConstant = (((R - B_y) * (u + 0.5f * T_g.z) + A_y - tau) / (cos_phi + sin_phi * (u + 0.5f * T_g.z)) -
                             startVals_f.y) /
                            T_f.y;
            slopeConstant =
                (sin_phi - cos_phi * (u + 0.5f * T_g.z)) / (T_f.y * (cos_phi + sin_phi * (u + 0.5f * T_g.z)));
        }

        for (int i = 0; i < N_f.x; i++) {
            const float x = (float)i * T_f.x + startVals_f.x;
            const int j = (int)ceilf(x * slopeConstant + shiftConstant);
            const float y = (float)j * T_f.y + startVals_f.y;

            if (x * x + y * y > rFOVsq) continue;

            const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
            const float num_low = tau - x * sin_phi + y * cos_phi - A_y;
            const float num_high = num_low + 2.0f * A_y;
            const float denom_low = (R_minus_x_dot_theta - B_y) * denom_scale;
            const float denom_high = (R_minus_x_dot_theta + B_y) * denom_scale;

            float hWeight_0, hWeight_1, hWeight_2;
            compute_hweights<isCurved>(num_low, num_high, denom_low, denom_high, Ty_cos, -Ty_sin, cos_phi < 0.0f, t_low,
                                       t_high, n_minus_half, n_plus_half, one_over_Tu, u0_over_Tu, hWeight_0, hWeight_1,
                                       hWeight_2);

            // tex2DLayered order: (X, Y, layer=Z)
            const float hSum = hWeight_0 + hWeight_1;
            const float y_12 = float(j) + 0.5f + ((hSum > 0.0f) ? (hWeight_1 / hSum) : 0.0f);
            g_output += tex2DLayered<float>(f, float(i) + 0.5f, y_12, iz) * hSum +
                        tex2DLayered<float>(f, float(i) + 0.5f, float(j + 2) + 0.5f, iz) * hWeight_2;
        }
        ray_denom = fabsf(u * sin_phi + cos_phi);
    }

    const uint64 out_idx = uint64(l) * uint64(N_g.z) * N_g.y + uint64(m) * N_g.z + n;
    const float scalar = T_f.x * sqrtf(1.0f + u * u) / ray_denom;
    if (accum)
        g[out_idx] += scalar * g_output;
    else
        g[out_idx] = scalar * g_output;
}

/**
 * PBCT forward projection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - rFOVsq: Radius of the field of view squared
 **/
__global__ void parallelBeamProjectorKernel_SF(float* g, int4 N_g, float4 T_g, float4 startVals_g,
                                               cudaTextureObject_t f, int4 N_f, float4 T_f, float4 startVals_f,
                                               float rFOVsq, const float2* __restrict__ phis_trig, bool accum) {
    const int l = threadIdx.x + blockIdx.x * blockDim.x;
    const int m = threadIdx.y + blockIdx.y * blockDim.y;
    const int n = threadIdx.z + blockIdx.z * blockDim.z;
    if (l >= N_g.x || m >= N_g.y || n >= N_g.z) return;
    if (m >= N_f.z) {
        if (!accum) g[uint64(l) * uint64(N_g.z) * N_g.y + uint64(m) * N_g.z + n] = 0.0f;
        return;
    }

    const float sin_phi = phis_trig[l].x;
    const float cos_phi = phis_trig[l].y;

    const float n_minus_half = (float)n - 0.5f;
    const float n_plus_half = (float)n + 0.5f;
    const float l_phi = T_f.x / fmaxf(fabsf(cos_phi), fabsf(sin_phi));
    const float C = T_f.x * T_f.x / (2.0f * T_g.z * l_phi);

    const float ds_ind_di = -T_f.x * sin_phi / T_g.z;
    const float ds_ind_dj = T_f.y * cos_phi / T_g.z;
    const float s_ind_offset = (startVals_f.y * cos_phi - startVals_f.x * sin_phi - startVals_g.z) / T_g.z;

    float g_output = 0.0f;

    if (fabsf(cos_phi) > fabsf(sin_phi)) {
        const float ds_ind_dj_inv = 1.0f / ds_ind_dj;
        float shiftConstant;
        if (ds_ind_dj > 0.0f)
            shiftConstant = (n_minus_half - C) * ds_ind_dj_inv;
        else
            shiftConstant = (n_plus_half + C) * ds_ind_dj_inv;

        for (int i = 0; i < N_f.x; i++) {
            const float s_ind_base = (float)i * ds_ind_di + s_ind_offset;
            const int j_min_A = (int)ceilf(shiftConstant - s_ind_base * ds_ind_dj_inv);
            const float s_ind_A = s_ind_base + (float)j_min_A * ds_ind_dj;

            const float cur_x = (float)i * T_f.x + startVals_f.x;
            const float cur_y = (float)j_min_A * T_f.y + startVals_f.y;
            if (cur_x * cur_x + cur_y * cur_y > rFOVsq) continue;

            const float weight_0 = fmaxf(0.0f, fminf(n_plus_half, s_ind_A + C) - fmaxf(n_minus_half, s_ind_A - C));
            const float weight_1 =
                fmaxf(0.0f, fminf(n_plus_half, s_ind_A + ds_ind_dj + C) - fmaxf(n_minus_half, s_ind_A + ds_ind_dj - C));

            // tex2DLayered order: (X, Y, layer=Z)
            const float wSum = weight_0 + weight_1;
            const float y_12 = float(j_min_A) + 0.5f + ((wSum > 0.0f) ? (weight_1 / wSum) : 0.0f);
            g_output += wSum * tex2DLayered<float>(f, float(i) + 0.5f, y_12, m) +
                        fmaxf(0.0f, fminf(n_plus_half, s_ind_A + 2.0f * ds_ind_dj + C) -
                                        fmaxf(n_minus_half, s_ind_A + 2.0f * ds_ind_dj - C)) *
                            tex2DLayered<float>(f, float(i) + 0.5f, float(j_min_A + 2) + 0.5f, m);
        }
    } else {
        const float ds_ind_di_inv = 1.0f / ds_ind_di;
        float shiftConstant;
        if (ds_ind_di > 0.0f)
            shiftConstant = (n_minus_half - C) * ds_ind_di_inv;
        else
            shiftConstant = (n_plus_half + C) * ds_ind_di_inv;

        for (int j = 0; j < N_f.y; j++) {
            const float s_ind_base = (float)j * ds_ind_dj + s_ind_offset;
            const int i_min_A = (int)ceilf(shiftConstant - s_ind_base * ds_ind_di_inv);
            const float s_ind_A = s_ind_base + (float)i_min_A * ds_ind_di;

            const float cur_x = (float)i_min_A * T_f.x + startVals_f.x;
            const float cur_y = (float)j * T_f.y + startVals_f.y;
            if (cur_x * cur_x + cur_y * cur_y > rFOVsq) continue;

            const float weight_0 = fmaxf(0.0f, fminf(n_plus_half, s_ind_A + C) - fmaxf(n_minus_half, s_ind_A - C));
            const float weight_1 =
                fmaxf(0.0f, fminf(n_plus_half, s_ind_A + ds_ind_di + C) - fmaxf(n_minus_half, s_ind_A + ds_ind_di - C));

            // tex2DLayered order: (X, Y, layer=Z)
            const float wSum = weight_0 + weight_1;
            const float x_12 = float(i_min_A) + 0.5f + ((wSum > 0.0f) ? (weight_1 / wSum) : 0.0f);
            g_output += wSum * tex2DLayered<float>(f, x_12, float(j) + 0.5f, m) +
                        fmaxf(0.0f, fminf(n_plus_half, s_ind_A + 2.0f * ds_ind_di + C) -
                                        fmaxf(n_minus_half, s_ind_A + 2.0f * ds_ind_di - C)) *
                            tex2DLayered<float>(f, float(i_min_A + 2) + 0.5f, float(j) + 0.5f, m);
        }
    }

    const uint64 out_idx = uint64(l) * uint64(N_g.z) * N_g.y + uint64(m) * N_g.z + n;
    if (accum)
        g[out_idx] += l_phi * g_output;
    else
        g[out_idx] = l_phi * g_output;
}

bool launchProject_SF(float* g, const int4& N_g, const float4& T_g, const float4& startVal_g, cudaTextureObject_t f_txt,
                      const int4& N_f, const float4& T_f, const float4& startVal_f, const parameters* params,
                      float rFOVsq, const float2* dev_phis_trig, bool accum) {
    dim3 dimBlock = setBlockSize(N_g);
    dim3 dimGrid = setGridSize(N_g, dimBlock);

    if (params->geometry == parameters::PARALLEL) {
        parallelBeamProjectorKernel_SF<<<dimGrid, dimBlock>>>(g, N_g, T_g, startVal_g, f_txt, N_f, T_f, startVal_f,
                                                              rFOVsq, dev_phis_trig, accum);
    } else if (params->geometry == parameters::FAN) {
        if (params->detectorType == parameters::FLAT) {
            fanBeamProjectorKernel_SF<false><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVal_g, f_txt, N_f, T_f,
                                                                    startVal_f, params->sod, params->sdd, params->tau,
                                                                    rFOVsq, dev_phis_trig, accum);
        } else {
            fanBeamProjectorKernel_SF<true><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVal_g, f_txt, N_f, T_f, startVal_f,
                                                                   params->sod, params->sdd, params->tau, rFOVsq,
                                                                   dev_phis_trig, accum);
        }
    } else if (params->geometry == parameters::CONE) {
        if (params->detectorType == parameters::FLAT) {
            coneBeamProjectorKernel_SF<false><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVal_g, f_txt, N_f, T_f,
                                                                     startVal_f, params->sod, params->sdd, params->tau,
                                                                     rFOVsq, dev_phis_trig, accum);
        } else {
            coneBeamProjectorKernel_SF<true><<<dimGrid, dimBlock>>>(g, N_g, T_g, startVal_g, f_txt, N_f, T_f,
                                                                    startVal_f, params->sod, params->sdd, params->tau,
                                                                    rFOVsq, dev_phis_trig, accum);
        }
    } else {
        return false;
    }

    return true;
}
