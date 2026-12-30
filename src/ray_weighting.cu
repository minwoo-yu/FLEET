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
// cuda module for ray weighting
////////////////////////////////////////////////////////////////////////////////
#include <c10/cuda/CUDACachingAllocator.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <iostream>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "../include/cuda_utils.cuh"
#include "../include/ramp_filter.cuh"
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

// /**
//  * Polar weight generation kernel (independent of view angle)
//  * Shapes:
//  * - w: [numRows] Detector Row
//  * - centerRow: Detector row center index
//  * - pixelHeight: Detector pixel height
//  * - sdd: Source to Detector Distance
//  **/
// __global__ void setPolarWeightsKernel(float* w, int numRows, float centerRow, float pixelHeight, float sdd) {
//     const int iv = blockIdx.x * blockDim.x + threadIdx.x;
//     if (iv >= numRows) return;
//
//     float v = (float(iv) - centerRow) * pixelHeight / sdd;
//     w[iv] = sqrtf(1.0f + v * v);
// }
//
// /**
//  * View-dependent polar weighting kernel
//  * Shapes:
//  * - g: [N.x, N.y, N.z] View x Detector Row x Detector Column
//  * - w_polar: [N.y] (if is1D) or [N.x, N.y]
//  * - doInverse: Divide by w_polar if true, else multiply
//  * - is1D: True when w_polar is view-independent [N.y]
//  **/
// __global__ void applyViewDependentPolarWeightsKernel(float* g, const float* w_polar, const int3 N, const bool
// doInverse,
//                                                      const bool is1D) {
//     const int i = threadIdx.x + blockIdx.x * blockDim.x;
//     const int j = threadIdx.y + blockIdx.y * blockDim.y;
//     const int k = threadIdx.z + blockIdx.z * blockDim.z;
//     if (i >= N.x || j >= N.y || k >= N.z) return;
//
//     const float wp = w_polar[is1D ? j : (i * N.y + j)];
//     const uint64 idx = uint64(i) * uint64(N.y) * N.z + uint64(j) * N.z + k;
//     g[idx] = doInverse ? (g[idx] / wp) : (g[idx] * wp);
// }

/**
 * Pre-ramp ray/view weight application kernel
 * Shapes:
 * - g: [N.x, N.y, N.z] View x Detector Row x Detector Column
 * - w_view: [N.x, N.z] View x Detector Column (optional)
 * - w_ray: [N.y, N.z] Detector Row x Detector Column (optional)
 **/
__global__ void applyWeightsKernel(float* g, const float* w_view, const float* w_ray, int3 N) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int k = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= N.x || j >= N.y || k >= N.z) return;

    const uint64 idx_g = uint64(i) * uint64(N.y) * N.z + uint64(j) * N.z + k;
    float val = g[idx_g];
    if (w_ray != NULL) val *= w_ray[j * N.z + k];
    if (w_view != NULL) val *= w_view[i * N.z + k];
    g[idx_g] = val;
}

/**
 * Parker short-scan view weight generation kernel
 * Shapes:
 * - w: [numAngles, numCols] View x Detector Column
 * - phis: [numAngles] View angles in radians
 * - gamma: Fan angle offset from tau
 * - thres: Short-scan overscan margin ((angularRange - PI) / 2)
 * - plus_or_minus: Sign of angular increment (T_phi)
 * - centerCol: Detector column center index
 * - pixelWidth: Detector pixel width
 * - sod: Source to Isocenter Distance
 * - sdd: Source to Detector Distance
 * - detectorType: FLAT or CURVED
 **/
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
        float delta_alpha = atanf(pixelWidth / sdd);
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

/**
 * Per-view weight multiplication kernel (1 block = 1 view)
 * Shapes:
 * - w: [numAngles, numCols] View x Detector Column
 * - viewMult: [numAngles] Scalar weight multiplier per view
 * - overwrite: Write viewMult directly if true, else multiply onto w
 **/
__global__ void applyViewMultipliersKernel(float* w, const float* viewMult, int numAngles, int numCols,
                                           bool overwrite) {
    const int i = blockIdx.x;
    if (i >= numAngles) return;

    const float mult = viewMult[i];
    float* row = w + size_t(i) * size_t(numCols);
    for (int j = threadIdx.x; j < numCols; j += blockDim.x) {
        row[j] = overwrite ? mult : (row[j] * mult);
    }
}

__host__ __device__ __forceinline__ float computeOffsetS(int u_idx, int geometry, float centerCol, float pixelWidth,
                                                         float sod, float sdd, int detectorType, float tau) {
    if (geometry == parameters::PARALLEL) {
        return (float(u_idx) - centerCol) * pixelWidth;
    }
    if (detectorType == parameters::FLAT) {
        const float u = (float(u_idx) - centerCol) * pixelWidth / sdd;
        return (sod * u - tau) / sqrtf(1.0f + u * u);
    }
    const float alpha = (float(u_idx) - centerCol) * atanf(pixelWidth / sdd);
    return sod * sinf(alpha) - tau * cosf(alpha);
}

/**
 * Pre-ramp offset-scan redundancy weight kernel
 * Shapes:
 * - w: [numRows, numCols] Detector Row x Detector Column
 * - geometry: PARALLEL, FAN, or CONE
 * - delta: Signed half-width of overlapping region (+|s_min| if right longer, -|s_max| if left longer)
 **/
__global__ void setOffsetScanWeightsKernel(float* w, int geometry, int numRows, int numCols, float centerCol,
                                           float pixelWidth, float sod, float sdd, int detectorType, float tau,
                                           float delta, bool overwrite) {
    const int u_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (u_idx >= numCols) return;

    const float s = computeOffsetS(u_idx, geometry, centerCol, pixelWidth, sod, sdd, detectorType, tau);

    float theWeight;
    if (delta == 0.0f) {
        theWeight = (s == 0.0f) ? 0.5f : 1.0f;
    } else {
        const float t = s / delta;  // <= -1: truncated edge (0), [-1, 1]: overlap (cos²), >= 1: unpaired (1)
        if (t <= -1.0f)
            theWeight = 0.0f;
        else if (t >= 1.0f)
            theWeight = 1.0f;
        else {
            const float c = cosf(0.25f * float(PI) * (t - 1.0f));
            theWeight = c * c;
        }
    }
    const float mult = fmaxf(1e-12f, theWeight);
    for (int v = 0; v < numRows; v++) {
        if (overwrite)
            w[v * numCols + u_idx] = mult;
        else
            w[v * numCols + u_idx] *= mult;
    }
}

/**
 * Pre-ramp detector axis offset (tau) correction kernel
 * Shapes:
 * - w: [numRows, numCols] Detector Row x Detector Column
 * - centerCol: Detector column center index
 * - pixelWidth: Detector pixel width
 * - sod: Source to Isocenter Distance
 * - sdd: Source to Detector Distance
 * - detectorType: FLAT or CURVED
 * - tau: Detector axis offset Distance
 **/
__global__ void setPreRampCorrectionKernel(float* w, int numRows, int numCols, float centerCol, float pixelWidth,
                                           float sod, float sdd, int detectorType, float tau) {
    const int u_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (u_idx >= numCols) return;

    float corr;
    if (detectorType == parameters::FLAT) {
        float u_val = (float(u_idx) - centerCol) * pixelWidth;
        corr = 1.0f + tau / sod * u_val / sdd;
    } else {
        float delta_alpha = atanf(pixelWidth / sdd);
        float alpha = delta_alpha * (float(u_idx) - centerCol);
        corr = cos(alpha) + tau / sod * sin(alpha);
    }
    for (int v = 0; v < numRows; v++) w[v * numCols + u_idx] *= corr;
}

/**
 * Pre-ramp inverse cosine weight generation kernel
 * Shapes:
 * - w: [numRows, numCols] Detector Row x Detector Column
 * - geometry: CONE or FAN
 * - pixelHeight / pixelWidth: Detector pixel size
 * - centerRow / centerCol: Detector center indices
 * - sod: Source to Isocenter Distance
 * - sdd: Source to Detector Distance
 * - detectorType: FLAT or CURVED
 **/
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
        const int u_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (u_idx >= numCols) return;

        float val = 1.0f;
        if (detectorType == parameters::FLAT) {
            float u_val = (float(u_idx) - centerCol) * pixelWidth / sdd;
            val = 1.0f / sqrt(1.0f + u_val * u_val);
        }
        for (int v = 0; v < numRows; v++) w[v * numCols + u_idx] = val;
    }
}
__device__ __forceinline__ float computeBackprojRayWeight(float u, float v, int geometry, int detectorType,
                                                          int engineType) {
    if (geometry == parameters::CONE) {
        if (detectorType == parameters::FLAT) {
            if (engineType == parameters::SF)
                return sqrtf((1.0f + u * u) * (1.0f + v * v));
            else
                return sqrtf(1.0f + u * u + v * v);
        } else {
            return sqrtf(1.0f + v * v);
        }
    } else if (geometry == parameters::FAN) {
        if (detectorType == parameters::FLAT) {
            return sqrtf(1.0f + u * u);
        } else if (engineType == parameters::SF) {
            return __fdividef(1.0f, cosf(u));
        }
    }
    return 1.0f;
}

/**
 * Detector-domain adjoint ray weighting kernel (D_{u,v} or 1 / D_{u,v})
 * Shapes:
 * - g_out, g_in: [N_g.x, N_g.y, N_g.z] View x Detector Row x Detector Column
 * - T_g: Detector Pixel Interval (isocenter scaled / radians for curved col)
 **/
__global__ void applyBackprojRayWeightsKernel(float* g_out, const float* g_in, const int4 N_g, const float4 T_g,
                                              const float4 startVals_g, const int geometry, const int detectorType,
                                              const int engineType, const bool doInverse) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= N_g.z || j >= N_g.y) return;

    const float u = float(k) * T_g.z + startVals_g.z;
    const float v = float(j) * T_g.y + startVals_g.y;
    const float w = computeBackprojRayWeight(u, v, geometry, detectorType, engineType);
    const float scale = doInverse ? __fdividef(1.0f, w) : w;

    const uint64 view_stride = uint64(N_g.y) * uint64(N_g.z);
    const uint64 pixel_offset = uint64(j) * uint64(N_g.z) + uint64(k);
    for (int i = blockIdx.z; i < N_g.x; i += gridDim.z) {
        const uint64 idx = uint64(i) * view_stride + pixel_offset;
        g_out[idx] = g_in[idx] * scale;
    }
}

// --- Weight Generators (Host functions) ---

static float* setViewWeights(parameters* params) {
    if (params->numAngles < 2 || params->phis == NULL) return NULL;
    const int N = params->numAngles;
    const float T_phi_raw = params->T_phi();
    const double T_phi = fabs(double(T_phi_raw));
    const bool isFull = params->angularRange >= 2.0f * PI - 1e-4f;
    const bool doParker = !isFull && params->geometry != parameters::PARALLEL;

    float* w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * N * params->numCols);
    if (doParker) {
        dim3 dimBlock(16, 16), dimGrid((N + 15) / 16, (params->numCols + 15) / 16);
        float gamma = asin(params->tau / sqrt(params->sod * params->sod + params->tau * params->tau));
        float thres = fmaxf(0.0f, (params->angularRange - PI) / 2.0f);
        setParkerWeightsKernel<<<dimGrid, dimBlock>>>(
            w, params->phis, N, params->numCols, gamma, thres, (T_phi_raw < 0.0f) ? -1.0f : 1.0f, params->centerCol,
            params->pixelWidth, params->sod, params->sdd, params->detectorType);
    }

    double period = 0.0;
    if (params->helicalPitch == 0.0f && isFull)
        period = 2.0 * PI;
    else if (params->geometry == parameters::PARALLEL && params->angularRange > PI + 1e-4f)
        period = PI;

    std::vector<float> h_phis(N);
    cudaMemcpy(h_phis.data(), params->phis, sizeof(float) * N, cudaMemcpyDeviceToHost);

    std::vector<float> h_mult(N);
    if (period > 0.0) {
        // Fold onto [0, period), sort, and assign trapezoidal widths.
        std::vector<double> theta(N), gaps(N);
        std::vector<int> order(N);
        for (int i = 0; i < N; i++) {
            theta[i] = fmod(fmod(double(h_phis[i] - h_phis[0]), period) + period, period);
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return theta[a] < theta[b]; });

        // Compute gaps and start after the largest gap.
        int maxIdx = 0;
        for (int m = 0; m < N; m++) {
            gaps[m] = (m + 1 < N ? theta[order[m + 1]] : theta[order[0]] + period) - theta[order[m]];
            if (gaps[m] > gaps[maxIdx]) maxIdx = m;
        }
        const int start = (maxIdx + 1) % N;

        // period in {PI, 2*PI}: 1.5*PI distinguishes 2*PI (needs 0.5x for opposite rays) from PI
        bool padOnLeft = false;
        const bool doOffset = (zeroPadForOffsetScanCols(params, padOnLeft) > 0);
        const double scale = ((!doOffset && period > 1.5 * PI) ? 0.5 : 1.0) / T_phi;
        for (int s = 0; s < N;) {
            int e = s;
            double sum = 0.0;
            do {
                const int m = (start + e++) % N;
                sum += 0.5 * (gaps[(m + N - 1) % N] + gaps[m]);
            } while (e < N && gaps[(start + e - 1) % N] < 1e-5);
            const float val = float(sum / (e - s) * scale);
            for (int k = s; k < e; k++) h_mult[order[(start + k) % N]] = val;
            s = e;
        }
    } else {
        // Short scan case.
        h_mult[0] = fabsf(h_phis[1] - h_phis[0]) / T_phi;
        h_mult[N - 1] = fabsf(h_phis[N - 1] - h_phis[N - 2]) / T_phi;
        for (int i = 1; i < N - 1; i++)
            h_mult[i] = 0.5f * (fabsf(h_phis[i + 1] - h_phis[i]) + fabsf(h_phis[i] - h_phis[i - 1])) / T_phi;
    }

    float* d_mult = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * N);
    cudaMemcpy(d_mult, h_mult.data(), sizeof(float) * N, cudaMemcpyHostToDevice);
    applyViewMultipliersKernel<<<N, 256>>>(w, d_mult, N, params->numCols, !doParker);
    c10::cuda::CUDACachingAllocator::raw_delete(d_mult);
    return w;
}

static float* setPreRampFilterWeights(parameters* params) {
    const bool isConeOrFan = params->geometry != parameters::PARALLEL;
    const bool isFull = params->angularRange >= 2.0f * PI - 1e-4f;
    bool padOnLeft = false;
    const bool doOffset = (zeroPadForOffsetScanCols(params, padOnLeft) > 0);
    if (params->offsetScan && !isFull) printf("Error: offsetScan requires at least 360 degree scan!\n");
    if (!isConeOrFan && !doOffset) return NULL;

    float* w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * params->numRows * params->numCols);
    const int gridCol = (params->numCols + 255) / 256;
    if (isConeOrFan) {
        const bool isCone = params->geometry == parameters::CONE;
        dim3 blockCos = isCone ? dim3(16, 16) : dim3(256, 1);
        dim3 gridCos((params->numCols + blockCos.x - 1) / blockCos.x, isCone ? (params->numRows + 15) / 16 : 1);
        setInverseCosineWeightKernel<<<gridCos, blockCos>>>(
            w, params->geometry, params->numRows, params->numCols, params->pixelHeight, params->pixelWidth,
            params->centerRow, params->centerCol, params->sod, params->sdd, params->detectorType);
        if (params->detectorType != parameters::FLAT || params->tau != 0.0f)
            setPreRampCorrectionKernel<<<gridCol, 256>>>(w, params->numRows, params->numCols, params->centerCol,
                                                         params->pixelWidth, params->sod, params->sdd,
                                                         params->detectorType, params->tau);
    }
    if (doOffset) {
        // source at +Y: s_min (u=0, left) / s_max (u=N-1, right) = signed distance from isocenter to edge rays.
        const float s_min = computeOffsetS(0, params->geometry, params->centerCol, params->pixelWidth, params->sod,
                                           params->sdd, params->detectorType, params->tau);
        const float s_max = computeOffsetS(params->numCols - 1, params->geometry, params->centerCol, params->pixelWidth,
                                           params->sod, params->sdd, params->detectorType, params->tau);
        const float delta = (fabsf(s_max) < fabsf(s_min)) ? -fabsf(s_max) : fabsf(s_min);
        setOffsetScanWeightsKernel<<<gridCol, 256>>>(w, params->geometry, params->numRows, params->numCols,
                                                     params->centerCol, params->pixelWidth, params->sod, params->sdd,
                                                     params->detectorType, params->tau, delta, !isConeOrFan);
    }
    return w;
}

// static float* setViewDependentPolarWeights(parameters* params) {
//     if (params->numRows <= 0) return NULL;
//
//     float* w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(sizeof(float) * params->numRows);
//     setPolarWeightsKernel<<<(params->numRows + 255) / 256, 256>>>(w, params->numRows, params->centerRow,
//                                                                   params->pixelHeight, params->sdd);
//     return w;
// }

// ---  Wrapper Functions ---
bool applyPreRampFilterWeights(float* g, parameters* params) {
    float* w_view = NULL;
    float* w_ray = NULL;
    const bool use_cache = (params->phis_version != 0);

    if (use_cache) {
        int dev_id = 0;
        cudaGetDevice(&dev_id);
        char key_buf[384];
        snprintf(key_buf, sizeof(key_buf), "pre_d%d_%d_%d_%d_%d_%a_%a_%a_%a_%a_%a_%a_%a_%d_%llu", dev_id,
                 params->geometry, params->detectorType, params->numRows, params->numCols, params->pixelHeight,
                 params->pixelWidth, params->centerRow, params->centerCol, params->sod, params->sdd, params->tau,
                 params->helicalPitch, int(params->offsetScan), (unsigned long long)params->phis_version);
        std::string key(key_buf);

        weight_cache::mutex.lock();
        if (weight_cache::weights.find(key) != weight_cache::weights.end()) {
            w_ray = weight_cache::weights[key].w_ray;
            w_view = weight_cache::weights[key].w_view;
        } else {
            w_ray = setPreRampFilterWeights(params);
            w_view = setViewWeights(params);
            weight_cache::weights[key] = {w_ray, w_view};
            weight_cache::order.push_back(key);

            if (weight_cache::order.size() > weight_cache::MAX_CACHE_SIZE) {
                weight_cache::weights.extract(weight_cache::order.front()).mapped().clear();
                weight_cache::order.pop_front();
            }
        }
        weight_cache::mutex.unlock();
    } else {
        w_ray = setPreRampFilterWeights(params);
        w_view = setViewWeights(params);
    }

    if (w_ray != NULL || w_view != NULL) {
        int3 N = make_int3(params->numAngles, params->numRows, params->numCols);
        dim3 dimBlock = setBlockSize(N);
        dim3 dimGrid(int(ceil(double(N.x) / double(dimBlock.x))), int(ceil(double(N.y) / double(dimBlock.y))),
                     int(ceil(double(N.z) / double(dimBlock.z))));
        applyWeightsKernel<<<dimGrid, dimBlock>>>(g, w_view, w_ray, N);
    }
    if (!use_cache) {
        if (w_ray) c10::cuda::CUDACachingAllocator::raw_delete(w_ray);
        if (w_view) c10::cuda::CUDACachingAllocator::raw_delete(w_view);
    }
    return true;
}

// bool applyViewDependentPolarWeights(float* g, parameters* params, float* w_in, bool doInverse) {
//     int3 N = make_int3(params->numAngles, params->numRows, params->numCols);
//
//     float* w = NULL;
//     bool is_temp_w = false;
//
//     if (w_in == NULL) {
//         w = setViewDependentPolarWeights(params);
//         is_temp_w = true;
//     } else {
//         // If external weight is provided, we copy it to GPU
//         w = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(params->numRows * params->numAngles * sizeof(float));
//         cudaMemcpy(w, w_in, params->numRows * params->numAngles * sizeof(float), cudaMemcpyHostToDevice);
//         is_temp_w = true;
//     }
//
//     if (w == NULL) return false;
//
//     dim3 dimBlock = setBlockSize(N);
//     dim3 dimGrid = setGridSize(N, dimBlock);
//     applyViewDependentPolarWeightsKernel<<<dimGrid, dimBlock>>>(g, w, N, doInverse, w_in == NULL);
//
//     if (is_temp_w && w) {
//         c10::cuda::CUDACachingAllocator::raw_delete(w);
//     }
//
//     return true;
// }

bool needsBackprojRayWeights(const parameters* params) {
    if (params == NULL) return false;
    if (params->geometry == parameters::CONE) return true;
    if (params->geometry == parameters::FAN) {
        return (params->detectorType == parameters::FLAT || params->engineType == parameters::SF);
    }
    return false;
}

bool applyBackprojRayWeights(float* g_out, const float* g_in, parameters* params, bool doInverse) {
    if (g_out == NULL || g_in == NULL || params == NULL || !params->geometryDefined(false)) return false;

    if (!needsBackprojRayWeights(params)) {
        if (g_out != g_in) {
            cudaError_t status = cudaMemcpy(g_out, g_in, params->projectionData_numberOfElements() * sizeof(float),
                                            cudaMemcpyDeviceToDevice);
            if (status != cudaSuccess) {
                fprintf(stderr, "applyBackprojRayWeights cudaMemcpy failed: %s\n", cudaGetErrorString(status));
                return false;
            }
        }
        return true;
    }

    int4 N_g;
    float4 T_g;
    float4 startVal_g;
    setProjectionParams(params, N_g, T_g, startVal_g, true);

    dim3 dimBlock(32, 8, 1);
    int gridZ = (N_g.x < 65535) ? N_g.x : 65535;
    dim3 dimGrid((N_g.z + dimBlock.x - 1) / dimBlock.x, (N_g.y + dimBlock.y - 1) / dimBlock.y, gridZ);

    applyBackprojRayWeightsKernel<<<dimGrid, dimBlock>>>(g_out, g_in, N_g, T_g, startVal_g, params->geometry,
                                                         params->detectorType, params->engineType, doInverse);

    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        fprintf(stderr, "applyBackprojRayWeightsKernel failed: %s\n", cudaGetErrorString(status));
        return false;
    }
    return true;
}
