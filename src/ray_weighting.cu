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
// cuda module for ray weighting
////////////////////////////////////////////////////////////////////////////////
#include <c10/cuda/CUDACachingAllocator.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <thrust/device_ptr.h>
#include <thrust/fill.h>

#include <iostream>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../include/cuda_utils.h"
#include "../include/ray_weighting.cuh"

namespace weight_cache {
struct WeightCacheEntry {
    float* w_ray = nullptr;
    float* w_view = nullptr;
    void clear() {
        if (w_ray) c10::cuda::CUDACachingAllocator::raw_delete(w_ray);
        if (w_view) c10::cuda::CUDACachingAllocator::raw_delete(w_view);
    }
};
static std::unordered_map<std::string, WeightCacheEntry> weights;
static std::list<std::string> order;
static std::mutex mutex;
static const size_t MAX_CACHE_SIZE = 64;
}  // namespace weight_cache

#ifndef PI
#define PI 3.141592653589793
#endif

using namespace std;

__global__ void setPolarWeightsKernel(float* w, int numAngles, int numRows, float centerRow, float pixelHeight,
                                      float sdd) {
    const int iphi = blockIdx.x * blockDim.x + threadIdx.x;
    const int iv = blockIdx.y * blockDim.y + threadIdx.y;
    if (iphi >= numAngles || iv >= numRows) return;

    float v = (float(iv) - centerRow) * pixelHeight / sdd;
    w[iphi * numRows + iv] = sqrt(1.0f + v * v);
}

__global__ void applyViewDependentPolarWeightsKernel(float* g, const float* w_polar, const int3 N,
                                                     const bool doInverse) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= N.x || j >= N.y || k >= N.z) return;

    if (doInverse)
        g[uint64(i) * uint64(N.y * N.z) + uint64(j * N.z + k)] /= w_polar[i * N.y + j];
    else
        g[uint64(i) * uint64(N.y * N.z) + uint64(j * N.z + k)] *= w_polar[i * N.y + j];
}

__global__ void applyWeightsKernel(float* g, const float* w_view, const float* w_ray, int3 N) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= N.x || j >= N.y || k >= N.z) return;

    const uint64 idx_g = uint64(i) * uint64(N.y * N.z) + uint64(j * N.z + k);
    float val = g[idx_g];
    if (w_ray != NULL) val *= w_ray[j * N.z + k];
    if (w_view != NULL) val *= w_view[i * N.z + k];
    g[idx_g] = val;
}

__global__ void setParkerWeightsKernel(float* w, const float* phis, int numAngles, int numCols, float gamma,
                                       float thres, float plus_or_minus, float centerCol, float pixelWidth, float sod,
                                       float sdd, int detectorType) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= numAngles || j >= numCols) return;

    float beta = fabsf(phis[i] - phis[0]);

    float alpha, alpha_c, theWeight;
    if (detectorType == parameters::FLAT) {
        float u_val = (float(j) - centerCol) * pixelWidth;
        alpha = plus_or_minus * atan(u_val / sdd) - gamma;
        alpha_c = -alpha;
    } else {
        float delta_alpha = atan(pixelWidth / sdd / 2.0f) * 2.0f;
        alpha = plus_or_minus * delta_alpha * (float(j) - centerCol) - gamma;
        alpha_c = -alpha;
    }

    if (beta < 2.0f * (thres + alpha))
        theWeight = pow(sin(PI / 4.0f * beta / (thres + alpha)), 2.0f);
    else if (beta < PI + alpha - alpha_c)
        theWeight = 1.0f;
    else if (beta < PI + 2.0f * thres)
        theWeight = pow(cos(PI / 4.0f * (beta - alpha + alpha_c - PI) / (thres + alpha_c)), 2.0f);
    else
        theWeight = 0.0f;

    w[i * numCols + j] = max(1e-8f, theWeight);
}

__global__ void setRedundantAndNonEquispacedViewWeightsKernel(float* w, const float* phis, int numAngles, int numCols,
                                                              float T_phi, float angularRange, float helicalPitch) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= numAngles || j >= numCols) return;
    // For non-equispaced measurements
    float theWeight = 1.0f;  // 1 in default
    if (numAngles >= 2) {
        if (i == 0) {
            theWeight = fabs(phis[1] - phis[0]) / T_phi;
        } else if (i == numAngles - 1) {
            theWeight = fabs(phis[numAngles - 1] - phis[numAngles - 2]) / T_phi;
        } else {
            theWeight = 0.5f * (fabs(phis[i + 1] - phis[i]) + fabs(phis[i] - phis[i - 1])) / T_phi;
        }
    }
    w[i * numCols + j] *= theWeight;
    // For redundant measurements (1/2 in default)
    if (helicalPitch == 0.0f && angularRange > 2.0f * PI + 1e-4f) {
        float viewWeight = 0.0f;
        for (int k = 0; k < numAngles; k++) {
            // (\theta + \pi ) mod 2\pi - \pi
            float viewOffset = atan2(sin(float(k - i) * T_phi), cos(float(k - i) * T_phi));
            if (fabs(viewOffset) < T_phi)
                viewWeight += fmin(0.5f, viewOffset / T_phi + 0.5f) - fmax(-0.5f, viewOffset / T_phi - 0.5f);
        }
        if (viewWeight > 0) w[i * numCols + j] *= 1.0f / viewWeight;
    }
}

__global__ void setPreRampCorrectionKernel(float* w, int numRows, int numCols, float centerCol, float pixelWidth,
                                           float sod, float sdd, int detectorType, float tau) {
    const int v_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int u_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (v_idx >= numRows || u_idx >= numCols) return;

    if (detectorType == parameters::FLAT) {  // FLAT
        float u_val = (float(u_idx) - centerCol) * pixelWidth;
        w[v_idx * numCols + u_idx] *= (1.0f + tau / sod * u_val / sdd);
    } else {  // CURVED
        float delta_alpha = atan(pixelWidth / sdd / 2.0f) * 2;
        float alpha = delta_alpha * (float(u_idx) - centerCol);
        w[v_idx * numCols + u_idx] *= (cos(alpha) + tau / sod * sin(alpha));
    }
}

__global__ void setInverseCosineWeightKernel(float* w, int geometry, int numRows, int numCols, float pixelHeight,
                                             float pixelWidth, float centerRow, float centerCol, float sod, float sdd,
                                             int detectorType) {
    if (geometry == parameters::CONE) {
        const int v_idx = blockIdx.y * blockDim.y + threadIdx.y;
        const int u_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (v_idx >= numRows || u_idx >= numCols) return;

        float v_val = (float(v_idx) - centerRow) * pixelHeight;
        float u_val = (float(u_idx) - centerCol) * pixelWidth;

        if (detectorType == parameters::FLAT)  // FLAT
        {
            v_val /= sdd;
            u_val /= sdd;
            w[v_idx * numCols + u_idx] = 1.0f / sqrt(1.0f + u_val * u_val + v_val * v_val);
        } else  // CURVED
        {
            v_val /= sdd;
            // u is already in radians for curved detector
            w[v_idx * numCols + u_idx] = 1.0f / sqrt(1.0f + v_val * v_val);
        }
    } else if (geometry == parameters::FAN) {
        const int v_idx = blockIdx.y * blockDim.y + threadIdx.y;
        const int u_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (v_idx >= numRows || u_idx >= numCols) return;

        float u_val = (float(u_idx) - centerCol) * pixelWidth;
        if (detectorType == parameters::FLAT)  // FLAT
        {
            u_val /= sdd;
            w[v_idx * numCols + u_idx] = 1.0f / sqrt(1.0f + u_val * u_val);
        }
    }
}
// --- Weight Generators (Host functions) ---

static float* setViewWeights(parameters* params) {
    if (params->numAngles < 2 || params->phis == NULL) return NULL;
    float* phis = params->phis;

    // Initialize with 1.0 or Parker weights
    bool doParker = (params->numAngles > 1 && params->angularRange < 2.0 * PI - 1e-4 &&
                     (params->geometry == parameters::CONE || params->geometry == parameters::FAN));

    dim3 dimBlock(16, 16);
    dim3 dimGrid((params->numAngles + 15) / 16, (params->numCols + 15) / 16);

    float* w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * params->numAngles * params->numCols);
    if (doParker) {
        float gamma = asin(params->tau / sqrt(params->sod * params->sod + params->tau * params->tau));
        float beta_max = params->angularRange;
        float T_phi_sign = (params->T_phi() < 0.0) ? -1.0f : 1.0f;
        float thres = (beta_max - PI) / 2.0f;
        setParkerWeightsKernel<<<dimGrid, dimBlock>>>(w, phis, params->numAngles, params->numCols, gamma, thres,
                                                      T_phi_sign, params->centerCol, params->pixelWidth, params->sod,
                                                      params->sdd, params->detectorType);
    } else {
        thrust::device_ptr<float> w_ptr(w);
        thrust::fill(w_ptr, w_ptr + (size_t)params->numAngles * (size_t)params->numCols, 0.5f);
    }
    setRedundantAndNonEquispacedViewWeightsKernel<<<dimGrid, dimBlock>>>(w, phis, params->numAngles, params->numCols,
                                                                         fabsf(params->T_phi()), params->angularRange,
                                                                         params->helicalPitch);
    return w;
}

static float* setPreRampFilterWeights(parameters* params) {
    float* w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * params->numRows * params->numCols);
    thrust::fill(thrust::device_ptr<float>(w),
                 thrust::device_ptr<float>(w) + (size_t)params->numRows * (size_t)params->numCols, 1.0f);
    if (params->geometry == parameters::CONE || params->geometry == parameters::FAN) {
        dim3 dimBlock(16, 16);
        dim3 dimGrid((params->numCols + 15) / 16, (params->numRows + 15) / 16);
        setInverseCosineWeightKernel<<<dimGrid, dimBlock>>>(
            w, params->geometry, params->numRows, params->numCols, params->pixelHeight, params->pixelWidth,
            params->centerRow, params->centerCol, params->sod, params->sdd, params->detectorType);

        // float gamma = asin(params->tau / sqrt(params->sod * params->sod + params->tau * params->tau));
        // float T_phi_sign = (params->T_phi() < 0.0) ? -1.0f : 1.0f;
        setPreRampCorrectionKernel<<<dimGrid, dimBlock>>>(w, params->numRows, params->numCols, params->centerCol,
                                                          params->pixelWidth, params->sod, params->sdd,
                                                          params->detectorType, params->tau);
    }
    return w;
}

static float* setViewDependentPolarWeights(parameters* params) {
    if (params->numAngles <= 0 || params->numRows <= 0) return NULL;

    float* w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * params->numAngles * params->numRows);
    dim3 dimBlock(16, 16);
    dim3 dimGrid((params->numAngles + 15) / 16, (params->numRows + 15) / 16);

    setPolarWeightsKernel<<<dimGrid, dimBlock>>>(w, params->numAngles, params->numRows, params->centerRow,
                                                 params->pixelHeight, params->sdd);

    return w;
}

// ---  Wrapper Functions ---
bool applyPreRampFilterWeights(float* g, parameters* params)

{
    char key_buf[128];
    sprintf(key_buf, "pre_%d_%d_%d_%.4f_%.4f_%.4f_%d", params->numAngles, params->numRows, params->numCols, params->sod,
            params->sdd, params->angularRange, params->geometry);
    std::string key(key_buf);

    float* w_view = NULL;
    float* w_ray = NULL;

    weight_cache::mutex.lock();
    if (weight_cache::weights.find(key) != weight_cache::weights.end()) {
        w_ray = weight_cache::weights[key].w_ray;
        w_view = weight_cache::weights[key].w_view;
    } else {
        w_ray = setPreRampFilterWeights(params);
        w_view = setViewWeights(params);
        weight_cache::WeightCacheEntry entry;
        entry.w_ray = w_ray;
        entry.w_view = w_view;
        weight_cache::weights[key] = entry;
        weight_cache::order.push_back(key);

        if (weight_cache::order.size() > weight_cache::MAX_CACHE_SIZE) {
            weight_cache::weights.extract(weight_cache::order.front()).mapped().clear();
            weight_cache::order.pop_front();
        }
    }
    weight_cache::mutex.unlock();

    if (w_ray == NULL && w_view == NULL) return true;

    cudaSetDevice(0);
    int3 N = make_int3(params->numAngles, params->numRows, params->numCols);
    dim3 dimBlock = setBlockSize(N);
    dim3 dimGrid(int(ceil(double(N.x) / double(dimBlock.x))), int(ceil(double(N.y) / double(dimBlock.y))),
                 int(ceil(double(N.z) / double(dimBlock.z))));
    applyWeightsKernel<<<dimGrid, dimBlock>>>(g, w_view, w_ray, N);

    return true;
}


bool applyViewDependentPolarWeights(float* g, parameters* params, float* w_in, bool doInverse) {
    cudaSetDevice(0);
    int3 N = make_int3(params->numAngles, params->numRows, params->numCols);

    float* w = NULL;
    bool is_temp_w = false;

    if (w_in == NULL) {
        w = setViewDependentPolarWeights(params);
        is_temp_w = true;
    } else {
        // If external weight is provided, we copy it to GPU
        w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(params->numRows * params->numAngles * sizeof(float));
        cudaMemcpy(w, w_in, params->numRows * params->numAngles * sizeof(float), cudaMemcpyHostToDevice);
        is_temp_w = true;
    }

    if (w == NULL) return false;

    dim3 dimBlock = setBlockSize(N);
    dim3 dimGrid = setGridSize(N, dimBlock);
    applyViewDependentPolarWeightsKernel<<<dimGrid, dimBlock>>>(g, w, N, doInverse);

    if (is_temp_w && w) {
        c10::cuda::CUDACachingAllocator::raw_delete(w);
    }

    return true;
}
