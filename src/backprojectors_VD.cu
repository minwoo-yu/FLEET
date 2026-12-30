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
#include "../include/cuda_utils.cuh"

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
template <bool isCurved, bool doExtrapolation>
__global__ void coneBeamBackprojectorKernel_VD(const float* __restrict__ g, const int4 N_g, const float4 T_g,
                                               const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                               const float4 T_f, const float4 startVals_f, const float R,
                                               const float tau, const float rFOVsq,
                                               const float2* __restrict__ phis_trig) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_S;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 slice_stride = uint64(N_f.y) * N_f.x;
    uint64 idx = uint64(k) * slice_stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, slice_stride);
        return;
    }
    const float z = k * T_f.z + startVals_f.z;

    const float v0_over_Tv = __fdividef(startVals_g.y, T_g.y);
    const float Tz_over_Tv = __fdividef(T_f.z, T_g.y);
    const float v_phi_x_start_num = __fdividef(z, T_g.y);
    const float one_over_Tu = __fdividef(1.0f, T_g.z);
    const float u0_over_Tu = startVals_g.z * one_over_Tu;
    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);
    float vals[NUM_S] = {0.0f};

#pragma unroll 1
    for (int l = 0; l < N_g.x; l++) {
        const float sin_phi = phis_trig[l].x;
        const float cos_phi = phis_trig[l].y;

        const float R_minus_x_dot_theta_inv = __fdividef(1.0f, R - x * cos_phi - y * sin_phi);  // 1 / depth from source
        const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;        // tan(gamma)

        float v_denom_inv, u_ind;  // 1 / source-to-voxel dist for v projection, detector col index
        if constexpr (isCurved) {
            const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
            const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
            v_denom_inv = rsqrtf(dx * dx + dy * dy);  // 1 / Euclidean distance
            u_ind = atanf(u_val) * one_over_Tu - u0_over_Tu;
        } else {
            v_denom_inv = R_minus_x_dot_theta_inv;  // same depth for flat detector
            u_ind = u_val * one_over_Tu - u0_over_Tu;
        }

        const float backprojectionWeight = v_denom_inv * v_denom_inv;
        const float v_phi_x_step_A = Tz_over_Tv * v_denom_inv;
        const float v_phi_x_first = v_phi_x_start_num * v_denom_inv - v0_over_Tv;
        const float v_last = v_phi_x_first + float(NUM_S - 1) * v_phi_x_step_A;
        const float* view_ptr = g + uint64(l) * view_stride;

        if constexpr (doExtrapolation) {
            const float uc = fminf(fmaxf(u_ind, 0.0f), float(N_g.z - 1));
            const int cu = min(int(uc), max(0, N_g.z - 2));
            const int c1_off = (N_g.z > 1) ? 1 : 0;
            const int r1_off = (N_g.y > 1) ? N_g.z : 0;
            const float au = uc - float(cu);
            const bool below = (v_last <= 0.0f);
            const bool above = (v_phi_x_first >= float(N_g.y - 1));
            if (below || above) {
                const float* rp = view_ptr + ((below ? 0 : N_g.y - 1) * N_g.z + cu);
                const float a0 = __ldg(rp);
                const float a1 = __ldg(rp + c1_off);
                const float val = fmaf(au, a1 - a0, a0) * backprojectionWeight;
#pragma unroll
                for (int k_offset = 0; k_offset < NUM_S; k_offset++) vals[k_offset] += val;
                continue;
            }
#pragma unroll
            for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                const float vc = fminf(fmaxf(v_phi_x_first + k_offset * v_phi_x_step_A, 0.0f), float(N_g.y - 1));
                const int r0 = min(int(vc), max(0, N_g.y - 2));  // starting detector row index
                const float av = vc - float(r0);
                const float* rp = view_ptr + (r0 * N_g.z + cu);  // clamped row pointer
                const float v00 = __ldg(rp);
                const float v01 = __ldg(rp + c1_off);
                const float v10 = __ldg(rp + r1_off);
                const float v11 = __ldg(rp + r1_off + c1_off);
                const float top = fmaf(au, v01 - v00, v00);
                const float bot = fmaf(au, v11 - v10, v10);
                vals[k_offset] = fmaf(fmaf(av, bot - top, top), backprojectionWeight, vals[k_offset]);
            }
        } else {
            if (v_last <= -1.0f || v_phi_x_first >= float(N_g.y)) continue;
            // pre-clamped column indices + zeroed out-of-bounds weights keep the 2x2 load branchless
            const int idx0 = int(floorf(u_ind));
            const float au = u_ind - float(idx0);
            const int c0 = min(max(idx0, 0), N_g.z - 1);
            const int c1 = min(max(idx0 + 1, 0), N_g.z - 1);
            const float wc0 = (idx0 >= 0 && idx0 < N_g.z) ? (1.0f - au) : 0.0f;
            const float wc1 = (idx0 + 1 >= 0 && idx0 + 1 < N_g.z) ? au : 0.0f;
#pragma unroll
            for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                const float v_ind = v_phi_x_first + k_offset * v_phi_x_step_A;
                const int r0 = int(floorf(v_ind));  // starting detector row index
                const float av = v_ind - float(r0);
                const float wr0 = ((r0 >= 0 && r0 < N_g.y) ? (1.0f - av) : 0.0f) * backprojectionWeight;
                const float wr1 = ((r0 + 1 >= 0 && r0 + 1 < N_g.y) ? av : 0.0f) * backprojectionWeight;
                // rp*: clamped row pointers
                const float* rp0 = view_ptr + min(max(r0, 0), N_g.y - 1) * N_g.z;
                const float* rp1 = view_ptr + min(max(r0 + 1, 0), N_g.y - 1) * N_g.z;
                const float top = fmaf(wc0, __ldg(rp0 + c0), wc1 * __ldg(rp0 + c1));
                const float bot = fmaf(wc0, __ldg(rp1 + c0), wc1 * __ldg(rp1 + c1));
                vals[k_offset] = fmaf(wr0, top, fmaf(wr1, bot, vals[k_offset]));
            }
        }
    }
    const float scalar = T_f.x * T_f.y * T_f.z / (T_g.y * T_g.z);  // "R" has already been calibrated in FBPscalar
    store_slices(f + idx, slice_stride, vals, scalar);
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
__global__ void fanBeamBackprojectorKernel_VD(const float* __restrict__ g, const int4 N_g, const float4 T_g,
                                              const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                              const float4 T_f, const float4 startVals_f, const float R,
                                              const float tau, const float rFOVsq,
                                              const float2* __restrict__ phis_trig) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_S;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 slice_stride = uint64(N_f.y) * N_f.x;
    uint64 idx = uint64(k) * slice_stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, slice_stride);
        return;
    }
    float vals[NUM_S] = {0.0f};
    const float one_over_Tu = __fdividef(1.0f, T_g.z);  // 1 / T_g.z (pixel width or angular step)
    const float u0_over_Tu = startVals_g.z * one_over_Tu;
    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);
    const uint64 row_off = uint64(k) * uint64(N_g.z);

    if (k + NUM_S <= N_g.y) {
#pragma unroll 2
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;

            const float R_minus_x_dot_theta_inv =
                __fdividef(1.0f, R - x * cos_phi - y * sin_phi);                              // 1 / depth from source
            const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;  // tan(gamma)

            float dist_inv, u_ind;
            if constexpr (isCurved) {
                const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
                const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
                dist_inv = rsqrtf(dx * dx + dy * dy);  // 1 / Euclidean distance
                u_ind = atanf(u_val) * one_over_Tu - u0_over_Tu;
            } else {
                dist_inv = R_minus_x_dot_theta_inv;  // same depth for flat detector
                u_ind = u_val * one_over_Tu - u0_over_Tu;
            }
            const int idx0 = int(floorf(u_ind));
            const float alpha = u_ind - float(idx0);
            // pre-clamped column indices (when doExtrapolation)
            const int c0 = doExtrapolation ? min(max(idx0, 0), N_g.z - 1) : idx0;
            const int c1 = doExtrapolation ? min(max(idx0 + 1, 0), N_g.z - 1) : (idx0 + 1);
            const bool valid_c0 = doExtrapolation || (idx0 >= 0 && idx0 < N_g.z);
            const bool valid_c1 = doExtrapolation || (idx0 + 1 >= 0 && idx0 + 1 < N_g.z);
            const float backprojectionWeight = doWeight ? (dist_inv * dist_inv) : dist_inv;
            const float* base = g + uint64(l) * view_stride + row_off;
#pragma unroll
            for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                vals[k_offset] = fmaf(load_g_2tap_pre<doExtrapolation>(rp, c0, c1, valid_c0, valid_c1, alpha),
                                      backprojectionWeight, vals[k_offset]);
            }
        }
    } else {
        const int z_end = doExtrapolation ? NUM_S : (N_g.y - k);
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;

            const float R_minus_x_dot_theta_inv =
                __fdividef(1.0f, R - x * cos_phi - y * sin_phi);                              // 1 / depth from source
            const float u_val = (cos_phi * y - sin_phi * x + tau) * R_minus_x_dot_theta_inv;  // tan(gamma)

            float dist_inv, u_ind;
            if constexpr (isCurved) {
                const float dx = fabsf(R * cos_phi + tau * sin_phi - x);
                const float dy = fabsf(R * sin_phi - tau * cos_phi - y);
                dist_inv = rsqrtf(dx * dx + dy * dy);  // 1 / Euclidean distance
                u_ind = atanf(u_val) * one_over_Tu - u0_over_Tu;
            } else {
                dist_inv = R_minus_x_dot_theta_inv;  // same depth for flat detector
                u_ind = u_val * one_over_Tu - u0_over_Tu;
            }
            const int idx0 = int(floorf(u_ind));
            const float alpha = u_ind - float(idx0);
            // pre-clamped column indices (when doExtrapolation)
            const int c0 = doExtrapolation ? min(max(idx0, 0), N_g.z - 1) : idx0;
            const int c1 = doExtrapolation ? min(max(idx0 + 1, 0), N_g.z - 1) : (idx0 + 1);
            const bool valid_c0 = doExtrapolation || (idx0 >= 0 && idx0 < N_g.z);
            const bool valid_c1 = doExtrapolation || (idx0 + 1 >= 0 && idx0 + 1 < N_g.z);
            const float backprojectionWeight = doWeight ? (dist_inv * dist_inv) : dist_inv;
            const float* view_ptr = g + uint64(l) * view_stride;

            for (int k_offset = 0; k_offset < z_end; k_offset++) {
                const int r = doExtrapolation ? min(k + k_offset, N_g.y - 1) : (k + k_offset);
                const float* rp = view_ptr + uint64(r) * uint64(N_g.z);
                vals[k_offset] = fmaf(load_g_2tap_pre<doExtrapolation>(rp, c0, c1, valid_c0, valid_c1, alpha),
                                      backprojectionWeight, vals[k_offset]);
            }
        }
    }
    const float scalar = doWeight ? (R * T_f.x * T_f.y * one_over_Tu) : (T_f.x * T_f.y * one_over_Tu);
    store_slices(f + idx, slice_stride, vals, scalar);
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
__global__ void parallelBeamBackprojectorKernel_VD(const float* __restrict__ g, const int4 N_g, const float4 T_g,
                                                   const float4 startVals_g, float* __restrict__ f, const int4 N_f,
                                                   const float4 T_f, const float4 startVals_f, const float rFOVsq,
                                                   const float2* __restrict__ phis_trig) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = (threadIdx.z + blockIdx.z * blockDim.z) * NUM_S;
    if (i >= N_f.x || j >= N_f.y || k >= N_f.z) return;

    const uint64 slice_stride = uint64(N_f.y) * N_f.x;
    uint64 idx = uint64(k) * slice_stride + uint64(j) * N_f.x + i;

    const float x = i * T_f.x + startVals_f.x;
    const float y = j * T_f.y + startVals_f.y;
    if (x * x + y * y > rFOVsq) {
        clear_slices(f + idx, slice_stride);
        return;
    }
    const float one_over_Tu = __fdividef(1.0f, T_g.z);
    const float u0_over_Tu = startVals_g.z * one_over_Tu;
    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);
    const uint64 row_off = uint64(k) * uint64(N_g.z);

    float vals[NUM_S] = {0.0f};

    if (k + NUM_S <= N_g.y) {
#pragma unroll 2
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;
            const float u_ind = (cos_phi * y - sin_phi * x) * one_over_Tu - u0_over_Tu;
            const int idx0 = int(floorf(u_ind));
            const float alpha = u_ind - float(idx0);
            // pre-clamped column indices (when doExtrapolation)
            const int c0 = doExtrapolation ? min(max(idx0, 0), N_g.z - 1) : idx0;
            const int c1 = doExtrapolation ? min(max(idx0 + 1, 0), N_g.z - 1) : (idx0 + 1);
            const bool valid_c0 = doExtrapolation || (idx0 >= 0 && idx0 < N_g.z);
            const bool valid_c1 = doExtrapolation || (idx0 + 1 >= 0 && idx0 + 1 < N_g.z);
            const float* base = g + uint64(l) * view_stride + row_off;

#pragma unroll
            for (int k_offset = 0; k_offset < NUM_S; k_offset++) {
                const float* rp = base + uint64(k_offset) * uint64(N_g.z);
                vals[k_offset] += load_g_2tap_pre<doExtrapolation>(rp, c0, c1, valid_c0, valid_c1, alpha);
            }
        }
    } else {
        const int z_end = doExtrapolation ? NUM_S : (N_g.y - k);
        for (int l = 0; l < N_g.x; l++) {
            const float sin_phi = phis_trig[l].x;
            const float cos_phi = phis_trig[l].y;
            const float u_ind = (cos_phi * y - sin_phi * x) * one_over_Tu - u0_over_Tu;
            const int idx0 = int(floorf(u_ind));
            const float alpha = u_ind - float(idx0);
            // pre-clamped column indices (when doExtrapolation)
            const int c0 = doExtrapolation ? min(max(idx0, 0), N_g.z - 1) : idx0;
            const int c1 = doExtrapolation ? min(max(idx0 + 1, 0), N_g.z - 1) : (idx0 + 1);
            const bool valid_c0 = doExtrapolation || (idx0 >= 0 && idx0 < N_g.z);
            const bool valid_c1 = doExtrapolation || (idx0 + 1 >= 0 && idx0 + 1 < N_g.z);
            const float* view_ptr = g + uint64(l) * view_stride;

            for (int k_offset = 0; k_offset < z_end; k_offset++) {
                const int r = doExtrapolation ? min(k + k_offset, N_g.y - 1) : (k + k_offset);
                const float* rp = view_ptr + uint64(r) * uint64(N_g.z);
                vals[k_offset] += load_g_2tap_pre<doExtrapolation>(rp, c0, c1, valid_c0, valid_c1, alpha);
            }
        }
    }

    const float scalar = T_f.x * T_f.y * one_over_Tu;
    store_slices(f + idx, slice_stride, vals, scalar);
}

bool launchBackproject_VD(const float* g, const int4& N_g, const float4& T_g, const float4& startVals_g, float* f,
                          const int4& N_f, const float4& T_f, const float4& startVals_f, const parameters* params,
                          float rFOVsq, const float2* dev_phis_trig, bool doWeight) {
    // Helical Geometry is not supported currently
    if (params->helicalPitch != 0.0 && params->geometry == parameters::CONE) {
        printf("Helical Geometry is not supported currently\n");
        return false;
    }

    int4 N_f_mod = make_int4(N_f.x, N_f.y, int(ceil(float(N_f.z) / float(NUM_S))), N_f.w);
    const dim3 dimBlock(16, 16, 1);
    dim3 dimGrid = setGridSize(N_f_mod, dimBlock);
    const bool doExtrapolation = params->doExtrapolation;
    const bool isCurved = (params->detectorType != parameters::FLAT);

    if (params->geometry == parameters::PARALLEL) {
        if (doExtrapolation)
            parallelBeamBackprojectorKernel_VD<true>
                <<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, N_f, T_f, startVals_f, rFOVsq, dev_phis_trig);
        else
            parallelBeamBackprojectorKernel_VD<false>
                <<<dimGrid, dimBlock>>>(g, N_g, T_g, startVals_g, f, N_f, T_f, startVals_f, rFOVsq, dev_phis_trig);
    } else if (params->geometry == parameters::FAN) {
        dispatch_bool3(isCurved, doWeight, doExtrapolation, [&](auto c, auto w, auto e) {
            fanBeamBackprojectorKernel_VD<c.value, w.value, e.value><<<dimGrid, dimBlock>>>(
                g, N_g, T_g, startVals_g, f, N_f, T_f, startVals_f, params->sod, params->tau, rFOVsq, dev_phis_trig);
        });
    } else if (params->geometry == parameters::CONE) {
        dispatch_bool3(isCurved, doExtrapolation, false, [&](auto c, auto e, auto) {
            coneBeamBackprojectorKernel_VD<c.value, e.value><<<dimGrid, dimBlock>>>(
                g, N_g, T_g, startVals_g, f, N_f, T_f, startVals_f, params->sod, params->tau, rFOVsq, dev_phis_trig);
        });
    } else {
        return false;
    }

    return true;
}
