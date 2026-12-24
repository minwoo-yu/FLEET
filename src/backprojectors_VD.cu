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
// cuda module for the voxel-driven backprojection
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "../include/backprojectors_VD.cuh"
#include "../include/cuda_utils.h"

// __global__ void curvedConeBeamWeightedHelicalBackprojectorKernel_VD(
//     cudaTextureObject_t g, const int4 N_g, const float4 T_g, const float4 startVals_g, float* __restrict__ f,
//     const int4 N_f, const float4 T_f, const float4 startVals_f, const float R, const float D, const float tau,
//     const float* __restrict__ phis, const float2* __restrict__ phis_trig) {
//     const int i = threadIdx.x + blockIdx.x * blockDim.x;
//     const int j = threadIdx.y + blockIdx.y * blockDim.y;
//     const int k = threadIdx.z + blockIdx.z * blockDim.z;
//     if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;
//     uint64 idx = uint64(k) * uint64(N_f.y * N_f.x) + uint64(j * N_f.x + i);

//     const float x = i * T_f.x + startVals_f.x;
//     const float y = j * T_f.y + startVals_f.y;
//     const float z = k * T_f.z + startVals_f.z;

//     const float Tv_inv = 1.0f / T_g.y;
//     const float Tu_inv = 1.0f / T_g.z;

//     const float atan_term = atan(2.0f * tau * R / (R * R - tau * tau));
//     const float twoPI_inv = 1.0f / (2.0f * PI);
//     const float neg_twoPI_pitch = -2.0f * PI * T_g.w;
//     const float neg_twoPI_pitch_inv = 1.0f / neg_twoPI_pitch;
//     const float v_min = 1.0f / d_v_min_inv;
//     const float v_max = 1.0f / d_v_max_inv;

//     float val = 0.0f;
//     for (int l = 0; l < N_g.x; l++) {
//         const float phi_cur = phis[l];
//         // const float z_source_over_T_v = (phi * T_g.w + startVals_g.w) * Tv_inv;
//         const float z_source = (phi_cur * T_g.w + startVals_g.w);
//         const float sin_phi = phis_trig[l].x;
//         const float cos_phi = phis_trig[l].y;

//         const float dist_from_source_components_x = fabs(R * cos_phi + tau * sin_phi - x);
//         const float dist_from_source_components_y = fabs(R * sin_phi - tau * cos_phi - y);
//         const float dist_from_source_inv = rsqrtf(dist_from_source_components_x * dist_from_source_components_x +
//                                                   dist_from_source_components_y * dist_from_source_components_y);

//         const float v_val = (z - z_source) * dist_from_source_inv;
//         const float centralWeight = helicalConeWeight_VD(v_val);
//         if (centralWeight > 0.0f) {
//             const float dist_from_source = 1.0f / dist_from_source_inv;

//             const float R_minus_x_dot_theta_inv = 1.0f / (R - x * cos_phi - y * sin_phi);

//             // const float backprojectionWeight = sqrtf(1.0f + v_val * v_val) * dist_from_source_inv;
//             const float backprojectionWeight = dist_from_source_inv;

//             const float u_val = atan((cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv);
//             const float u_arg = (u_val - startVals_g.z) * Tu_inv + 0.5f;
//             const float v_arg = (v_val - startVals_g.y) * Tv_inv + 0.5f;

//             // Calculate the View Redundancy Weight
//             const float phi_cur_conj = phi_cur - 2.0f * u_val + atan_term + PI;
//             const float cos_phi_conj = cos(phi_cur_conj);
//             const float sin_phi_conj = sin(phi_cur_conj);
//             const float dist_from_source_components_x_conj = fabs(R * cos_phi_conj + tau * sin_phi_conj - x);
//             const float dist_from_source_components_y_conj = fabs(R * sin_phi_conj - tau * cos_phi_conj - y);
//             const float dist_from_source_conj =
//                 sqrtf(dist_from_source_components_x_conj * dist_from_source_components_x_conj +
//                       dist_from_source_components_y_conj * dist_from_source_components_y_conj);
//             const float dist_from_source_inv_conj = 1.0f / dist_from_source_conj;

//             float sumWeights = 0.0f;

//             const float v_val_shift = neg_twoPI_pitch * dist_from_source_inv;

//             const float v_bound_A = (v_val_shift > 0.0f) ? (v_min - v_val) * dist_from_source * neg_twoPI_pitch_inv
//                                                          : (v_max - v_val) * dist_from_source * neg_twoPI_pitch_inv;
//             const float v_bound_B = (v_val_shift < 0.0f) ? (v_min - v_val) * dist_from_source * neg_twoPI_pitch_inv
//                                                          : (v_max - v_val) * dist_from_source * neg_twoPI_pitch_inv;

//             const int N_turns_below = max(int(ceil((d_phi_start - phi_cur) * twoPI_inv)), int(ceil(v_bound_A)));
//             const int N_turns_above = min(int(floor((d_phi_end - phi_cur) * twoPI_inv)), int(floor(v_bound_B)));
//             for (int iturn = N_turns_below; iturn <= N_turns_above; iturn++) {
//                 if (iturn != 0) sumWeights += helicalConeWeight_VD(v_val + iturn * v_val_shift);
//             }

//             const float v_val_conj = (z - (phi_cur_conj * T_g.w + startVals_g.w)) * dist_from_source_inv_conj;
//             const float v_val_shift_conj = neg_twoPI_pitch * dist_from_source_inv_conj;

//             const float v_bound_A_conj = (v_val_shift_conj > 0.0f)
//                                              ? (v_min - v_val_conj) * dist_from_source_conj * neg_twoPI_pitch_inv
//                                              : (v_max - v_val_conj) * dist_from_source_conj * neg_twoPI_pitch_inv;
//             const float v_bound_B_conj = (v_val_shift_conj < 0.0f)
//                                              ? (v_min - v_val_conj) * dist_from_source_conj * neg_twoPI_pitch_inv
//                                              : (v_max - v_val_conj) * dist_from_source_conj * neg_twoPI_pitch_inv;

//             const int N_turns_below_conj =
//                 max(int(ceil((d_phi_start - phi_cur_conj) * twoPI_inv)), int(ceil(v_bound_A_conj)));
//             const int N_turns_above_conj =
//                 min(int(floor((d_phi_end - phi_cur_conj) * twoPI_inv)), int(floor(v_bound_B_conj)));
//             for (int iturn = N_turns_below_conj; iturn <= N_turns_above_conj; iturn++)
//                 sumWeights += helicalConeWeight_VD(v_val_conj + iturn * v_val_shift_conj);

//             val += tex2DLayered<float>(g, u_arg, v_arg, l) * backprojectionWeight * centralWeight /
//                    (centralWeight + sumWeights);
//         }
//     }

//     // const float scalar = T_f.x * R * R;
//     const float scalar = T_f.x * T_f.y * T_f.z / (R * T_g.y * T_g.z);
//     f[idx] += val * scalar;
// }

// __global__ void coneBeamWeightedHelicalBackprojectorKernel_VD(cudaTextureObject_t g, const int4 N_g, const float4
// T_g,
//                                                                const float4 startVals_g, float* __restrict__ f,
//                                                                const int4 N_f, const float4 T_f,
//                                                                const float4 startVals_f, const float R, const float
//                                                                D, const float tau, const float* __restrict__ phis,
//                                                                const float2* __restrict__ phis_trig) {
//     const int i = threadIdx.x + blockIdx.x * blockDim.x;
//     const int j = threadIdx.y + blockIdx.y * blockDim.y;
//     const int k = threadIdx.z + blockIdx.z * blockDim.z;
//     if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;
//     uint64 idx = uint64(k) * uint64(N_f.y * N_f.x) + uint64(j * N_f.x + i);

//     const float x = i * T_f.x + startVals_f.x;
//     const float y = j * T_f.y + startVals_f.y;
//     const float z = k * T_f.z + startVals_f.z;

//     const float Tv_inv = 1.0f / T_g.y;
//     const float Tu_inv = 1.0f / T_g.z;

//     const float v_min = 1.0f / d_v_min_inv;
//     const float v_max = 1.0f / d_v_max_inv;
//     const float atan_term = atan(2.0f * tau * R / (R * R - tau * tau));
//     const float twoPI_inv = 1.0f / (2.0f * PI);
//     const float neg_twoPI_pitch = -2.0f * PI * T_g.w;
//     const float neg_twoPI_pitch_inv = 1.0f / neg_twoPI_pitch;

//     float val = 0.0f;
//     for (int l = 0; l < N_g.x; l++) {
//         const float phi_cur = phis[l];
//         // const float z_source_over_T_v = (phi * T_g.w + startVals_g.w) * Tv_inv;
//         const float z_source = (phi_cur * T_g.w + startVals_g.w);
//         const float sin_phi = phis_trig[l].x;
//         const float cos_phi = phis_trig[l].y;

//         const float R_minus_x_dot_theta = R - x * cos_phi - y * sin_phi;
//         const float R_minus_x_dot_theta_inv = 1.0f / R_minus_x_dot_theta;

//         const float v_val = (z - z_source) * R_minus_x_dot_theta_inv;
//         const float centralWeight = helicalConeWeight_VD(v_val);
//         if (centralWeight > 0.0f) {
//             const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;
//             const float u_arg = (u_val - startVals_g.z) * Tu_inv + 0.5f;
//             const float v_arg = (v_val - startVals_g.y) * Tv_inv + 0.5f;

//             // const float backprojectionWeight = sqrtf(1.0f + u_val * u_val) *
//             // R_minus_x_dot_theta_inv * R_minus_x_dot_theta_inv;
//             const float backprojectionWeight = sqrtf(1.0f + u_val * u_val + v_val * v_val) * R_minus_x_dot_theta_inv;

//             // Calculate the View Redundancy Weight
//             const float phi_cur_conj = phi_cur - 2.0f * atan(u_val) + atan_term + PI;
//             float s_conj, c_conj;
//             __sincosf(phi_cur_conj, &s_conj, &c_conj);
//             const float R_minus_x_dot_theta_conj = R - x * c_conj - y * s_conj;
//             const float R_minus_x_dot_theta_inv_conj = 1.0f / R_minus_x_dot_theta_conj;
//             float sumWeights = 0.0f;

//             const float v_val_shift = neg_twoPI_pitch * R_minus_x_dot_theta_inv;

//             const float v_bound_A = (v_val_shift > 0.0f) ? (v_min - v_val) * R_minus_x_dot_theta *
//             neg_twoPI_pitch_inv
//                                                          : (v_max - v_val) * R_minus_x_dot_theta *
//                                                          neg_twoPI_pitch_inv;
//             const float v_bound_B = (v_val_shift < 0.0f) ? (v_min - v_val) * R_minus_x_dot_theta *
//             neg_twoPI_pitch_inv
//                                                          : (v_max - v_val) * R_minus_x_dot_theta *
//                                                          neg_twoPI_pitch_inv;

//             const int N_turns_below = max(int(ceil((d_phi_start - phi_cur) * twoPI_inv)), int(ceil(v_bound_A)));
//             const int N_turns_above = min(int(floor((d_phi_end - phi_cur) * twoPI_inv)), int(floor(v_bound_B)));
//             for (int iturn = N_turns_below; iturn <= N_turns_above; iturn++) {
//                 if (iturn != 0) sumWeights += helicalConeWeight_VD(v_val + iturn * v_val_shift);
//             }

//             const float v_val_conj = (z - (phi_cur_conj * T_g.w + startVals_g.w)) * R_minus_x_dot_theta_inv_conj;
//             const float v_val_shift_conj = neg_twoPI_pitch * R_minus_x_dot_theta_inv_conj;

//             const float v_bound_A_conj = (v_val_shift_conj > 0.0f)
//                                              ? (v_min - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv
//                                              : (v_max - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv;
//             const float v_bound_B_conj = (v_val_shift_conj < 0.0f)
//                                              ? (v_min - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv
//                                              : (v_max - v_val_conj) * R_minus_x_dot_theta_conj * neg_twoPI_pitch_inv;

//             const int N_turns_below_conj =
//                 max(int(ceil((d_phi_start - phi_cur_conj) * twoPI_inv)), int(ceil(v_bound_A_conj)));
//             const int N_turns_above_conj =
//                 min(int(floor((d_phi_end - phi_cur_conj) * twoPI_inv)), int(floor(v_bound_B_conj)));
//             for (int iturn = N_turns_below_conj; iturn <= N_turns_above_conj; iturn++)
//                 sumWeights += helicalConeWeight_VD(v_val_conj + iturn * v_val_shift_conj);

//             val += tex2DLayered<float>(g, u_arg, v_arg, l) * backprojectionWeight * centralWeight /
//                    (centralWeight + sumWeights);
//         }
//     }

//     const float scalar = T_f.x * T_f.y * T_f.z / (R * T_g.y * T_g.z);
//     f[idx] += val * scalar;
// }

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

/**
 * CBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - R: Source to Isocenter Distance
 * - D: Source to Detector Distance
 * - tau: Detector axis offset Distance
 * - tiltAngle: Tilt angle in radians
 * - rFOVsq: Radius of the field of view squared
 **/
template <bool isCurved>
__global__ void coneBeamBackprojectorKernel_VD(cudaTextureObject_t g, const int4 N_g, const float4 T_g,
                                               const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                               const float4 T_f, const float4 startVals_f, const float R, const float D,
                                               const float tau, const float rFOVsq,
                                               const float2* __restrict__ phis_trig, bool accum) {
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
    const float z = k * T_f.z + startVals_f.z;

    const float v0_over_Tv = __fdividef(startVals_g.y, T_g.y);
    const float Tz_over_Tv = __fdividef(T_f.z, T_g.y);
    const float v_phi_x_start_num = __fdividef(z, T_g.y);
    const float Tu_inv = __fdividef(1.0f, T_g.z);
    float vals[NUM_SLICES_PER_THREAD] = {0.0f};

#pragma unroll 4
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R - x * cos_phi - y * sin_phi);
        const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;

        float v_denom_inv, u_arg;
        if constexpr (isCurved) {
            const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
            const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
            v_denom_inv = rsqrtf(dx * dx + dy * dy);
            u_arg = (atanf(u_val) - startVals_g.z) * Tu_inv + 0.5f;
        } else {
            v_denom_inv = R_minus_x_dot_theta_inv;
            u_arg = (u_val - startVals_g.z) * Tu_inv + 0.5f;
        }
        const float backprojectionWeight = v_denom_inv * v_denom_inv;
        const float v_phi_x_step_A = Tz_over_Tv * v_denom_inv;
        const float v_phi_x_first = v_phi_x_start_num * v_denom_inv - v0_over_Tv + 0.5f;
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++) {
            vals[k_offset] +=
                tex2DLayered<float>(g, u_arg, v_phi_x_first + k_offset * v_phi_x_step_A, l) * backprojectionWeight;
        }
    }
    const float scalar = T_f.x * T_f.y * T_f.z / (T_g.y * T_g.z);  // "R" has already been calibrated in FBPScaler
    store_slices(f + idx, stride, vals, scalar, accum);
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
__global__ void fanBeamBackprojectorKernel_VD(cudaTextureObject_t g, int4 N_g, float4 T_g, float4 startVals_g,
                                              float* __restrict__ f, int4 N_f, float4 T_f, float4 startVals_f, float R,
                                              float D, float tau, const float rFOVsq,
                                              const float2* __restrict__ phis_trig, bool accum) {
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
    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float iv = float(k) + 0.5f;              // v coordinate in detector pixels
    const float Tu_inv = __fdividef(1.0f, T_g.z);  // 1/u pixel size (normalized to sdd)
    const float u_shift = -startVals_g.z * Tu_inv + 0.5f;

#pragma unroll 4
    for (int l = 0; l < N_g.x; l++) {  // loop over view angle
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R - x * cos_phi - y * sin_phi);
        const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;

        float dist_inv, u_arg;
        if constexpr (isCurved) {
            const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
            const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
            dist_inv = rsqrtf(dx * dx + dy * dy);
            u_arg = (atanf(u_val) - startVals_g.z) * Tu_inv + 0.5f;
        } else {
            dist_inv = R_minus_x_dot_theta_inv;
            u_arg = u_val * Tu_inv + u_shift;
        }
        const float backprojectionWeight = doWeight ? (dist_inv * dist_inv) : dist_inv;
#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++)
            vals[k_offset] += tex2DLayered<float>(g, u_arg, iv + float(k_offset), l) * backprojectionWeight;
    }
    const float scalar = doWeight ? (R * T_f.x * T_f.y * Tu_inv) : (T_f.x * T_f.y * Tu_inv);
    store_slices(f + idx, stride, vals, scalar, accum);
}

/**
 * PBCT backprojection kernel
 * Shapes:
 * - g: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - f: [N_f.x, N_f.y, N_f.z] Volume x x Volume y x Volume z
 * - T: Detector Pixel or Recon. Voxel Interval (isocenter scaled)
 * - rFOVsq: Radius of the field of view squared
 **/
__global__ void parallelBeamBackprojectorKernel_VD(cudaTextureObject_t g, int4 N_g, float4 T_g, float4 startVals_g,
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
    const float Tu_inv = __fdividef(1.0f, T_g.z);
    const float s_shift = -startVals_g.z * Tu_inv + 0.5f;

    float vals[NUM_SLICES_PER_THREAD] = {0.0f};
    const float iv = float(k) + 0.5f;

#pragma unroll 4
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float u_arg = (cos_phi * y - sin_phi * x) * Tu_inv + s_shift;

#pragma unroll
        for (int k_offset = 0; k_offset < NUM_SLICES_PER_THREAD; k_offset++)
            vals[k_offset] += tex2DLayered<float>(g, u_arg, iv + float(k_offset), l);
    }

    const float scalar = T_f.x * T_f.y * Tu_inv;
    store_slices(f + idx, stride, vals, scalar, accum);
}

bool launchBackproject_VD(cudaTextureObject_t g_txt, const int4& N_g_chunk, const float4& T_g, const float4& startVal_g,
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
        parallelBeamBackprojectorKernel_VD<<<dimGrid_slab, dimBlock_slab>>>(
            g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, rFOVsq, dev_phis_trig, accum);
    } else if (params->geometry == parameters::FAN) {
        const bool isCurved = (params->detectorType != parameters::FLAT);
        if (isCurved && doWeight)
            fanBeamBackprojectorKernel_VD<true, true><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else if (isCurved)
            fanBeamBackprojectorKernel_VD<true, false><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else if (doWeight)
            fanBeamBackprojectorKernel_VD<false, true><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else
            fanBeamBackprojectorKernel_VD<false, false><<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f, params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
    } else if (params->geometry == parameters::CONE) {
        if (params->detectorType == parameters::FLAT)
            coneBeamBackprojectorKernel_VD<false>
                <<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f,
                                                  params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
        else
            coneBeamBackprojectorKernel_VD<true>
                <<<dimGrid_slab, dimBlock_slab>>>(g_txt, N_g_chunk, T_g, startVal_g, f, N_f, T_f, startVal_f,
                                                  params->sod, params->sdd, params->tau, rFOVsq, dev_phis_trig, accum);
    } else {
        return false;
    }

    return true;
}
