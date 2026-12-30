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
// cuda module for GPU-based ramp and Hilbert filters
////////////////////////////////////////////////////////////////////////////////
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cufft.h>

#include <algorithm>
#include <cstdio>
#include <iostream>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../include/cpu_utils.h"
#include "../include/cuda_utils.cuh"
#include "../include/ramp_filter.cuh"

double timeSamples(int i, int N);
// std::vector<double> HilbertTransformImpulseResponse(int N, int whichDirection);

namespace filter_cache {
struct FilterCacheEntry {
    int device_id = 0;
    cufftHandle fft_plan = 0;
    cufftHandle ifft_plan = 0;
    float* H_filter = nullptr;
    // cufftComplex* cH_filter = nullptr;
    void clear() {
        c10::cuda::CUDAGuard guard(device_id);
        if (fft_plan) cufftDestroy(fft_plan);
        if (ifft_plan) cufftDestroy(ifft_plan);
        if (H_filter) c10::cuda::CUDACachingAllocator::raw_delete(H_filter);
        // if (cH_filter) c10::cuda::CUDACachingAllocator::raw_delete(cH_filter);
    }
};
static std::unordered_map<std::string, FilterCacheEntry> filter;
static std::list<std::string> order;
static std::mutex mutex;
static const size_t MAX_CACHE_SIZE = 64;
}  // namespace filter_cache

__global__ void multiplyRampFilterKernel(cufftComplex* G, const float* H, int3 N, float scalar) {
    const int k = threadIdx.x + blockIdx.x * blockDim.x;
    const int j = threadIdx.y + blockIdx.y * blockDim.y;
    const int i = threadIdx.z + blockIdx.z * blockDim.z;
    if (i >= N.z || j >= N.y || k >= N.x) return;
    uint64 ind = uint64(i) * uint64(N.y) * N.x + uint64(j) * N.x + k;
    const float h = H[k] * scalar;
    G[ind].x *= h;
    G[ind].y *= h;
}

// __global__ void multiplyComplexFilterKernel(cufftComplex* G, const cufftComplex* H, int3 N, float scalar) {
//     const int k = threadIdx.x + blockIdx.x * blockDim.x;
//     const int j = threadIdx.y + blockIdx.y * blockDim.y;
//     const int i = threadIdx.z + blockIdx.z * blockDim.z;
//     if (i >= N.z || j >= N.y || k >= N.x) return;
//     uint64 ind = uint64(i) * uint64(N.y) * N.x + uint64(j) * N.x + k;
//
//     const float hr = H[k].x * scalar;
//     const float hi = H[k].y * scalar;
//     const float realPart = G[ind].x * hr - G[ind].y * hi;
//     const float imagPart = G[ind].x * hi + G[ind].y * hr;
//
//     G[ind].x = realPart;
//     G[ind].y = imagPart;
// }

__global__ void setPaddedDataKernel(float* data_padded, float* data, int3 N, int N_pad, int start_i, int start_j,
                                    int totalTasks, FastDivmod fd_rows, int numExtrapolate, const float4 T,
                                    const float4 startVals, const float R, const float helicalPitch) {
    const int task_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (task_idx >= totalTasks || k >= N_pad) return;

    unsigned int quo, rem;
    fd_rows.divmod((unsigned int)(start_j + task_idx), quo, rem);
    const int view_idx = start_i + (int)quo;  // view index
    const int row_idx = (int)rem;             // row index

    float* data_block_start = &data[uint64(view_idx) * uint64(N.z) * N.y + uint64(row_idx) * N.z];
    float val = 0.0f;

    if (k < N.z) {
        if (helicalPitch == 0.0f) {
            val = data_block_start[k];
        } else {
            const float last_v_sample = float(N.y - 1);
            float* aProj = &data[uint64(view_idx) * uint64(N.z) * N.y];
            const float theShift = helicalPitch / R * (k * T.z + startVals.z);
            const float row_new = row_idx * T.y + startVals.y;
            const float row_old = row_new - theShift;

            const float row_ind = (row_old - startVals.y) / T.y;
            if (row_ind <= 0.0f) {
                val = aProj[k];
            } else if (row_ind >= last_v_sample) {
                val = aProj[(N.y - 1) * N.z + k];
            } else {
                const int row_low = int(row_ind);
                const int row_high = row_low + 1;
                const float drow = row_ind - float(row_low);
                val = (1.0f - drow) * aProj[row_low * N.z + k] + drow * aProj[row_high * N.z + k];
            }
        }
    } else if (numExtrapolate > 0) {
        if (k < N.z + numExtrapolate) {
            val = data_block_start[N.z - 1];  // rightVal
        } else if (k >= N_pad - numExtrapolate) {
            val = data_block_start[0];  // leftVal
        }
    }

    data_padded[uint64(task_idx) * uint64(N_pad) + uint64(k)] = val;
}

__global__ void setFilteredDataKernel(float* data_padded, float* data, int3 N, int N_pad, int start_i, int start_j,
                                      int totalTasks, FastDivmod fd_rows, const float4 T, const float4 startVals,
                                      const float R, const float helicalPitch) {
    const int task_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (task_idx >= totalTasks || k >= N.z) return;

    unsigned int quo, rem;
    fd_rows.divmod((unsigned int)(start_j + task_idx), quo, rem);
    const int view_idx = start_i + (int)quo;  // view index
    const int row_idx = (int)rem;             // row index

    float* data_block_start = &data[uint64(view_idx) * uint64(N.z) * N.y + uint64(row_idx) * N.z];

    if (helicalPitch == 0.0f) {
        data_block_start[k] = data_padded[uint64(task_idx) * uint64(N_pad) + uint64(k)];
    } else {
        const float last_v_sample = float(N.y - 1);
        const float theShift = helicalPitch / R * (k * T.z + startVals.z);
        const float row_new = row_idx * T.y + startVals.y;
        const float row_old = row_new + theShift;

        const float row_ind = (row_old - startVals.y) / T.y;
        if (row_ind <= 0.0f) {
            data_block_start[k] = data_padded[uint64(task_idx) * uint64(N_pad) + uint64(k)];
        } else if (row_ind >= last_v_sample) {
            uint64 startIdx_global = (uint64)start_i * N.y + start_j;
            int last_row_b_idx = (int)((uint64)view_idx * N.y + N.y - 1 - startIdx_global);
            if (last_row_b_idx >= 0 && last_row_b_idx < totalTasks)
                data_block_start[k] = data_padded[uint64(last_row_b_idx) * uint64(N_pad) + uint64(k)];
        } else {
            const int row_low = int(row_ind);
            const int row_high = row_low + 1;
            const float drow = row_ind - float(row_low);
            uint64 startIdx_global = (uint64)start_i * N.y + start_j;
            int b_low = (int)((uint64)view_idx * N.y + row_low - startIdx_global);
            int b_high = (int)((uint64)view_idx * N.y + row_high - startIdx_global);
            float val_low = 0.0f;
            float val_high = 0.0f;
            if (b_low >= 0 && b_low < totalTasks) val_low = data_padded[uint64(b_low) * uint64(N_pad) + uint64(k)];
            if (b_high >= 0 && b_high < totalTasks) val_high = data_padded[uint64(b_high) * uint64(N_pad) + uint64(k)];
            data_block_start[k] = (1.0f - drow) * val_low + drow * val_high;
        }
    }
}

// cufftComplex* HilbertTransformFrequencyResponse(int N, parameters* params, float scalar, float sampleShift) {
//     cudaError_t cudaStatus = cudaSuccess;
//     std::vector<double> h_d;
//     if (sampleShift == 0.0)
//         h_d = HilbertTransformImpulseResponse(N, 0);
//     else if (sampleShift > 0.0) {
//         h_d = HilbertTransformImpulseResponse(N, 1);
//         params->colShiftFromFilter -= 0.5;
//     } else {
//         h_d = HilbertTransformImpulseResponse(N, -1);
//         params->colShiftFromFilter += 0.5;
//     }
//     float T = params->pixelWidth * params->sod / params->sdd;
//     std::vector<float> h(N);
//     for (int i = 0; i < N; i++) {
//         h[i] = float(h_d[i] * scalar / float(N));
//         if (i != 0 && params->detectorType == parameters::CURVED) {
//             double s = timeSamples(i, N) * T / params->sod;
//             double temp = s / sin(s);
//             h[i] *= temp;
//         }
//     }
//
//     // Make cuFFT Plans
//     cufftHandle forward_plan;
//     if (CUFFT_SUCCESS != cufftPlan1d(&forward_plan, N, CUFFT_R2C, 1)) {
//         fprintf(stderr, "Failed to plan 1d r2c fft");
//         return NULL;
//     }
//
//     float* dev_h = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(N * sizeof(float));
//     if (cudaMemcpy(dev_h, h.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
//         fprintf(stderr, "cudaMemcpy(Hilbert filter) failed!\n");
//         c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
//         cufftDestroy(forward_plan);
//         return NULL;
//     }
//
//     // Make data for the result of the FFT
//     int N_over2 = N / 2 + 1;
//     cufftComplex* dev_H = (cufftComplex*)c10::cuda::CUDACachingAllocator::raw_alloc(N_over2 * sizeof(cufftComplex));
//
//     if (cufftExecR2C(forward_plan, (cufftReal*)dev_h, dev_H) != CUFFT_SUCCESS) {
//         printf("cufftExecR2C failed!\n");
//     }
//     if (cudaDeviceSynchronize() != cudaSuccess) {
//         fprintf(stderr, "cudaDeviceSynchronize failed!\n");
//         printf("cudaDeviceSynchronize Error: %s\n", cudaGetErrorString(cudaStatus));
//         cufftDestroy(forward_plan);
//         c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
//         c10::cuda::CUDACachingAllocator::raw_delete(dev_H);
//         return NULL;
//     }
//
//     // get result
//     cufftComplex* H_Hilb = new cufftComplex[N_over2];
//     if (cudaMemcpy(H_Hilb, dev_H, N_over2 * sizeof(cufftComplex), cudaMemcpyDeviceToHost) != cudaSuccess) {
//         fprintf(stderr, "cudaMemcpy failed!\n");
//         printf("cudaMemcpy Error: %s\n", cudaGetErrorString(cudaStatus));
//         delete[] H_Hilb;
//         cufftDestroy(forward_plan);
//         c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
//         c10::cuda::CUDACachingAllocator::raw_delete(dev_H);
//         return NULL;
//     }
//
//     float theExponent = 1.0;
//     if (params->FBPlowpass >= 2.0) {
//         theExponent = 1.0 / (1.0 - log2(1.0 + cos(PI / params->FBPlowpass)));
//         for (int i = 0; i < N_over2; i++) {
//             float omega = float(i) * PI / N;
//             float theWeight = pow(std::max(0.0, (double)cos(omega)), 2.0 * theExponent);
//
//             H_Hilb[i].x *= theWeight;
//             H_Hilb[i].y *= theWeight;
//         }
//     }
//     cufftDestroy(forward_plan);
//     c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
//     c10::cuda::CUDACachingAllocator::raw_delete(dev_H);
//
//     return H_Hilb;
// }

float* rampFilterFrequencyResponseMagnitude(int N, parameters* params, float scalar) {
    cudaError_t cudaStatus = cudaSuccess;
    std::vector<float> h = rampImpulseResponse_modified(N, params);

    // Make cuFFT Plans
    cufftHandle forward_plan;
    if (CUFFT_SUCCESS != cufftPlan1d(&forward_plan, N, CUFFT_R2C, 1)) {
        fprintf(stderr, "Failed to plan 1d r2c fft");
        return NULL;
    }

    float* dev_h = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(N * sizeof(float));
    if (cudaMemcpy(dev_h, h.data(), N * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy(ramp filter) failed!\n");
        c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
        cufftDestroy(forward_plan);
        return NULL;
    }

    // Make data for the result of the FFT
    int N_over2 = N / 2 + 1;
    cufftComplex* dev_H = (cufftComplex*)c10::cuda::CUDACachingAllocator::raw_alloc(N_over2 * sizeof(cufftComplex));

    if (cufftExecR2C(forward_plan, (cufftReal*)dev_h, dev_H) != CUFFT_SUCCESS) {
        fprintf(stderr, "cufftExecR2C failed!\n");
        cufftDestroy(forward_plan);
        c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
        c10::cuda::CUDACachingAllocator::raw_delete(dev_H);
        return NULL;
    }
    cudaStatus = cudaDeviceSynchronize();
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaDeviceSynchronize failed: %s\n", cudaGetErrorString(cudaStatus));
        cufftDestroy(forward_plan);
        c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
        c10::cuda::CUDACachingAllocator::raw_delete(dev_H);
        return NULL;
    }

    // get result
    std::vector<cufftComplex> H_ramp(N_over2);
    cudaStatus = cudaMemcpy(H_ramp.data(), dev_H, N_over2 * sizeof(cufftComplex), cudaMemcpyDeviceToHost);
    if (cudaStatus != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy failed: %s\n", cudaGetErrorString(cudaStatus));
        cufftDestroy(forward_plan);
        c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
        c10::cuda::CUDACachingAllocator::raw_delete(dev_H);
        return NULL;
    }

    float theExponent = (params->FBPlowpass >= 2.0) ? (1.0 / (1.0 - log2(1.0 + cos(PI / params->FBPlowpass)))) : 0.0f;
    float* H_real = new float[N_over2];
    for (int i = 0; i < N_over2; i++) {
        H_real[i] = H_ramp[i].x * scalar / float(N);
        if (theExponent > 0.0f) {
            float omega = float(i) * PI / N;
            H_real[i] *= pow(std::max(0.0, (double)cos(omega)), 2.0 * theExponent);
        }
    }
    cufftDestroy(forward_plan);
    c10::cuda::CUDACachingAllocator::raw_delete(dev_h);
    c10::cuda::CUDACachingAllocator::raw_delete(dev_H);

    return H_real;
}

bool conv1D(float*& g, parameters* params, float scalar, int which, float sampleShift) {
    bool retVal = true;
    // cudaSetDevice(0);

    int N_H = optimalFFTsize(2 * params->numCols);
    int N_H_over2 = N_H / 2 + 1;

    int4 N_g;
    float4 T_g;
    float4 startVal_g;  // N_g: proj data sizes, T_g: sampling intervals, startVal_g: coordinates
    setProjectionParams(params, N_g, T_g, startVal_g, true);

    int numRows = params->numRows;
    int numAngles = params->numAngles;
    if (numAngles == 1) {
        numRows = 1;
        numAngles = params->numRows;
    }
    uint64 numTotalTasks = (uint64)numAngles * (uint64)numRows;
    uint64 N_batch = 512;  // Using the provided value as Batch size
    int numChunks = int(ceil(float(numTotalTasks) / float(N_batch)));

    // Cache lookup (shape-determining & geometric params only; scalar is applied in multiply kernel)
    int dev_id = 0;
    cudaGetDevice(&dev_id);
    char key_buf[256];
    snprintf(key_buf, sizeof(key_buf), "fbp_d%d_%d_%d_B%llu_%d_%d_%d_%a_%a_%a_%a_%a_%a", dev_id, which, N_H,
             (unsigned long long)N_batch, params->geometry, params->detectorType, params->rampID, params->pixelWidth,
             params->sod, params->sdd, params->FBPlowpass, params->muCoeff, sampleShift);
    std::string key(key_buf);

    cufftHandle fft_plan;
    cufftHandle ifft_plan;
    float* H_filter = 0;
    // cufftComplex* cH_filter = 0;

    {
        std::lock_guard<std::mutex> lock(filter_cache::mutex);
        auto it = filter_cache::filter.find(key);
        if (it != filter_cache::filter.end()) {
            auto& entry = it->second;
            fft_plan = entry.fft_plan;
            ifft_plan = entry.ifft_plan;
            H_filter = entry.H_filter;
            // cH_filter = entry.cH_filter;
        } else {
            if (CUFFT_SUCCESS != cufftPlan1d(&fft_plan, N_H, CUFFT_R2C, N_batch)) {
                fprintf(stderr, "Failed to plan 1d r2c fft (size %d, batch %llu)\n", N_H, (unsigned long long)N_batch);
                return false;
            }
            if (CUFFT_SUCCESS != cufftPlan1d(&ifft_plan, N_H, CUFFT_C2R, N_batch)) {
                fprintf(stderr, "Failed to plan 1d c2r ifft (size %d, batch %llu)\n", N_H, (unsigned long long)N_batch);
                cufftDestroy(fft_plan);
                return false;
            }
            float* H_real = NULL;
            // cufftComplex* H_comp = NULL;
            if (which == 0) H_real = rampFilterFrequencyResponseMagnitude(N_H, params, 1.0f);
            // else H_comp = HilbertTransformFrequencyResponse(N_H, params, 1.0f, sampleShift);

            if (H_real != NULL) {
                H_filter = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(N_H_over2 * sizeof(float));
                cudaError_t copyStatus = cudaMemcpy(H_filter, H_real, N_H_over2 * sizeof(float), cudaMemcpyHostToDevice);
                delete[] H_real;
                if (copyStatus != cudaSuccess) {
                    fprintf(stderr, "cudaMemcpy(H_filter) failed: %s\n", cudaGetErrorString(copyStatus));
                    c10::cuda::CUDACachingAllocator::raw_delete(H_filter);
                    cufftDestroy(fft_plan);
                    cufftDestroy(ifft_plan);
                    return false;
                }
            } else {
                fprintf(stderr, "Failed to build frequency response filter (which=%d)\n", which);
                cufftDestroy(fft_plan);
                cufftDestroy(ifft_plan);
                return false;
            }
            // else if (H_comp != NULL) {
            //     cH_filter = (cufftComplex*)c10::cuda::CUDACachingAllocator::raw_alloc(N_H_over2 * sizeof(cufftComplex));
            //     cudaMemcpy(cH_filter, H_comp, N_H_over2 * sizeof(cufftComplex), cudaMemcpyHostToDevice);
            //     delete[] H_comp;
            // }

            filter_cache::FilterCacheEntry entry;
            entry.device_id = dev_id;
            entry.fft_plan = fft_plan;
            entry.ifft_plan = ifft_plan;
            entry.H_filter = H_filter;
            // entry.cH_filter = cH_filter;
            filter_cache::filter[key] = entry;
            filter_cache::order.push_back(key);
            // FIFO Cache
            if (filter_cache::order.size() > filter_cache::MAX_CACHE_SIZE) {
                filter_cache::filter.extract(filter_cache::order.front()).mapped().clear();
                filter_cache::order.pop_front();
            }
        }
    }

    float helicalPitch = params->helicalPitch;
    // if (cH_filter == NULL || params->numRows == 1) helicalPitch = 0.0;
    helicalPitch = 0.0;

    // Allocate data for results using PyTorch caching allocator
    float* g_pad = (float*)c10::cuda::CUDACachingAllocator::raw_alloc((size_t)N_batch * N_H * sizeof(float));
    cufftComplex* G_filtered =
        (cufftComplex*)c10::cuda::CUDACachingAllocator::raw_alloc((size_t)N_batch * N_H_over2 * sizeof(cufftComplex));

    int3 dataSize = make_int3(N_H_over2, 1, N_batch);  // x: Frequency (fastest), z: Batch (slowest)
    int3 origSize = make_int3(numAngles, numRows, params->numCols);

    int numExtrapolate = 0;
    if (params->truncatedScan) numExtrapolate = std::min(N_H - params->numCols - 1, 100);

    if (retVal == true) {
        dim3 dimBlock_viewChunk = setBlockSize(dataSize);
        dim3 dimGrid_viewChunk = setGridSize(dataSize, dimBlock_viewChunk);

        for (int iChunk = 0; iChunk < numChunks; iChunk++) {
            uint64 startIdx = (uint64)iChunk * N_batch;
            int currentBatchTasks = (int)std::min(N_batch, numTotalTasks - startIdx);

            int start_i = (int)(startIdx / origSize.y);
            int start_j = (int)(startIdx % origSize.y);
            FastDivmod fd_rows(origSize.y);

            dim3 dimBlock_set(32, 16);
            dim3 dimGrid_setPadded((N_H + dimBlock_set.x - 1) / dimBlock_set.x,
                                   (currentBatchTasks + dimBlock_set.y - 1) / dimBlock_set.y);

            // zero-padding & extrapolation & correction
            setPaddedDataKernel<<<dimGrid_setPadded, dimBlock_set>>>(g_pad, g, origSize, N_H, start_i, start_j,
                                                                     currentBatchTasks, fd_rows, numExtrapolate, T_g,
                                                                     startVal_g, params->sod, helicalPitch);

            // FFT
            if (cufftExecR2C(fft_plan, (cufftReal*)g_pad, G_filtered) != CUFFT_SUCCESS) {
                fprintf(stderr, "cufftExecR2C failed!\n");
                retVal = false;
                break;
            }
            // Multiply Filter
            if (H_filter != 0)
                multiplyRampFilterKernel<<<dimGrid_viewChunk, dimBlock_viewChunk>>>(G_filtered, H_filter, dataSize,
                                                                                    scalar);
            // else if (cH_filter != 0)
            //     multiplyComplexFilterKernel<<<dimGrid_viewChunk, dimBlock_viewChunk>>>(G_filtered, cH_filter,
            //     dataSize,
            //                                                                            scalar);

            // IFFT
            if (cufftExecC2R(ifft_plan, (cufftComplex*)G_filtered, (cufftReal*)g_pad) != CUFFT_SUCCESS) {
                fprintf(stderr, "cufftExecC2R failed!\n");
                retVal = false;
                break;
            }

            dim3 dimGrid_setFiltered((origSize.z + dimBlock_set.x - 1) / dimBlock_set.x,
                                     (currentBatchTasks + dimBlock_set.y - 1) / dimBlock_set.y);
            // remove zero-padded region & correction
            setFilteredDataKernel<<<dimGrid_setFiltered, dimBlock_set>>>(g_pad, g, origSize, N_H, start_i, start_j,
                                                                         currentBatchTasks, fd_rows, T_g, startVal_g,
                                                                         params->sod, helicalPitch);
        }
    }
    c10::cuda::CUDACachingAllocator::raw_delete(g_pad);
    c10::cuda::CUDACachingAllocator::raw_delete(G_filtered);

    return retVal;
}

bool rampFilter1D(float*& g, parameters* params, float scalar) { return conv1D(g, params, scalar, 0); }

// bool Hilbert1D(float*& g, parameters* params, float scalar, float sampleShift) {
//     return conv1D(g, params, scalar, 1, sampleShift);
// }

double timeSamples(int i, int N) {
    if (i < N / 2)
        return double(i);
    else
        return double(i) - double(N);
}

void fftshift(float* h, int N) {
    for (int i = 0; i < N / 2; i++) {
        int i_conj = i + N / 2;
        float temp = h[i];
        h[i] = h[i_conj];
        h[i_conj] = temp;
    }
}

double rampImpulseResponse_bandLimited(int N, double T, int i, float mu) {
    double retVal;
    double s = timeSamples(i, N);
    if (s != 0.0)
        retVal = (2.0 * PI * s * mu * sin(2.0 * PI * mu * s) + cos(2.0 * PI * mu * s) - 1.0) / (PI * s * s);
    else
        retVal = 2.0 * PI * mu * mu;

    retVal = retVal / T;
    return retVal;
}

double rampImpulseResponse(int N, double T, int n, int rampID) {
    double retVal = 0.0;
    double s = timeSamples(n, N);
    double s_sq = s * s;
    switch (rampID) {
        case 0:
            retVal = 1.0 / (PI * (0.25 - s_sq)) * (0.75 - s_sq) / (2.25 - s_sq);
            break;
        case 1:
            retVal =
                (PI * pow(-1.0, s) / (0.25 - s_sq) - (2.0 * s_sq + 0.5) / ((s_sq - 0.25) * (s_sq - 0.25))) / (2.0 * PI);
            break;
        case 2:
            retVal = 1.0 / (PI * (0.25 - s_sq));  // sheep-logan filter
            break;
        case 3:
        case 4:
            retVal = 1.0 / (PI * (0.25 - s_sq)) * (2.5 - s_sq) / (2.25 - s_sq);
            break;
        case 5:
        case 6:
            retVal = 1.0 / (PI * (0.25 - s_sq)) * (s_sq * s_sq - 35.0 / 4.0 * s_sq + 259.0 / 16.0) /
                     ((25.0 / 4.0 - s_sq) * (9.0 / 4.0 - s_sq));
            break;
        case 7:
        case 8:
            retVal = 1.0 / (PI * (0.25 - s_sq)) *
                     (s_sq * s_sq * s_sq - 336.0 / 16.0 * s_sq * s_sq + 1974.0 / 16.0 * s_sq - 3229.0 / 16.0) /
                     ((s_sq - 49.0 / 4.0) * (s_sq - 25.0 / 4.0) * (s_sq - 9.0 / 4.0));
            break;
        case 9:
        case 10:
            retVal = 1.0 / (PI * (0.25 - s_sq)) *
                     (s_sq * s_sq * s_sq * s_sq - 165.0 / 4.0 * s_sq * s_sq * s_sq + 4389.0 / 8.0 * s_sq * s_sq -
                      86405.0 / 32.0 * s_sq + 1057221.0 / 256.0) /
                     ((s_sq - 81.0 / 4.0) * (s_sq - 49.0 / 4.0) * (s_sq - 25.0 / 4.0) * (s_sq - 9.0 / 4.0));
            break;
        default:
            if (s == 0.0)
                retVal = PI / 2.0;
            else
                retVal = (pow(-1.0, s) - 1.0) / (PI * s_sq);
    }
    retVal = retVal / T;
    return retVal;
}

std::vector<double> rampImpulseResponse(int N, double T, parameters* params) {
    std::vector<double> h(N);
    for (int i = 0; i < N; i++) {
        if (params->muCoeff == 0.0)
            h[i] = rampImpulseResponse(N, T, i, params->rampID);
        else
            h[i] = rampImpulseResponse(N, T, i, 2) -
                   rampImpulseResponse_bandLimited(N, T, i, fabs(params->muCoeff) * params->pixelWidth / (2.0 * PI));
    }
    return h;
}

// std::vector<double> HilbertTransformImpulseResponse(int N, int whichDirection) {
//     double shifter = 0.0;
//     if (whichDirection < 0)
//         shifter = -0.5;
//     else if (whichDirection > 0)
//         shifter = 0.5;
//
//     std::vector<double> h(N);
//     for (int i = 0; i < N; i++) {
//         double s = timeSamples(i, N) + shifter;
//         if (shifter != 0.0)
//             h[i] = 1.0 / (PI * s);
//         else {
//             if (i % 2 == 0)
//                 h[i] = 0.0;
//             else
//                 h[i] = 2.0 / (PI * s);
//         }
//     }
//     return h;
// }

std::vector<float> rampImpulseResponse_modified(int N, parameters* params) {
    float T = params->pixelWidth;
    if (params->geometry == parameters::FAN || params->geometry == parameters::CONE) {
        T *= params->sod / params->sdd;
    }

    std::vector<double> h_d = rampImpulseResponse(N, T, params);
    std::vector<float> h(N);
    for (int i = 0; i < N; i++) {
        h[i] = float(h_d[i]);

        if (i != 0 && params->detectorType == parameters::CURVED) {
            double s = timeSamples(i, N) * atan(T / params->sod);
            double temp = s / sin(s);
            h[i] *= float(temp * temp);
        }
    }
    return h;
}

__global__ void zeroPadForOffsetScanKernel(float* g_pad, const float* g, int numAngles, int numRows, int numCols,
                                           int N_add, bool padOnLeft) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    const int numColsPad = numCols + N_add;
    if (i >= numAngles || j >= numRows || k >= numColsPad) return;

    const uint64 row_in = (uint64(i) * numRows + j) * numCols;
    const uint64 row_out = (uint64(i) * numRows + j) * numColsPad;
    const int src_k = padOnLeft ? (k - N_add) : k;
    g_pad[row_out + k] = (src_k >= 0 && src_k < numCols) ? g[row_in + src_k] : 0.0f;
}

int zeroPadForOffsetScanCols(parameters* params, bool& padOnLeft) {
    padOnLeft = false;
    if (params == NULL || !params->offsetScan || params->helicalPitch != 0.0f ||
        params->angularRange < 2.0f * PI - 1e-4f)
        return 0;

    const float r = params->rFOV();
    int N_add = 0;
    if (params->geometry != parameters::PARALLEL) {
        const bool norm_save = params->normalizeConeAndFanCoordinateFunctions;
        params->normalizeConeAndFanCoordinateFunctions = true;

        float a_min = params->u(0), a_max = params->u(params->numCols - 1);
        if (params->detectorType == parameters::FLAT) {
            a_min = atanf(a_min);
            a_max = atanf(a_max);
        }
        const float abs_min = fabsf(params->sod * sinf(a_min) - params->tau * cosf(a_min));
        const float abs_max = fabsf(params->sod * sinf(a_max) - params->tau * cosf(a_max));
        padOnLeft = (abs_min < abs_max);

        const float r_ratio = std::max(-1.0f, std::min(1.0f, r / params->sod));
        const float tau_ratio = std::max(-1.0f, std::min(1.0f, params->tau / params->sod));
        const float alpha = asinf(padOnLeft ? -r_ratio : r_ratio) + asinf(tau_ratio);
        const float u_edge = (params->detectorType == parameters::FLAT) ? tanf(alpha) : alpha;
        N_add = padOnLeft ? int(ceilf(fabsf(params->u_inv(u_edge))))
                          : (int(ceilf(params->u_inv(u_edge))) - params->numCols);

        params->normalizeConeAndFanCoordinateFunctions = norm_save;
    } else {
        const float abs_min = fabsf(params->col(0)), abs_max = fabsf(params->col(params->numCols - 1));
        padOnLeft = (abs_min < abs_max);
        N_add = padOnLeft ? int(ceilf(fabsf(params->u_inv(-r)))) : (int(ceilf(params->u_inv(r))) - params->numCols);
    }
    return std::max(0, N_add);
}

float* zeroPadForOffsetScan_GPU(const float* g, parameters* params, int& N_add, bool& padOnLeft) {
    N_add = zeroPadForOffsetScanCols(params, padOnLeft);
    if (g == NULL || N_add <= 0) return NULL;

    const int numColsPad = params->numCols + N_add;
    const size_t nbytes = size_t(params->numAngles) * params->numRows * numColsPad * sizeof(float);
    float* g_pad = (float*)c10::cuda::CUDACachingAllocator::raw_alloc(nbytes);

    dim3 dimBlock(32, 8, 1);
    dim3 dimGrid((numColsPad + dimBlock.x - 1) / dimBlock.x, (params->numRows + dimBlock.y - 1) / dimBlock.y,
                 params->numAngles);
    zeroPadForOffsetScanKernel<<<dimGrid, dimBlock>>>(g_pad, g, params->numAngles, params->numRows, params->numCols,
                                                      N_add, padOnLeft);
    return g_pad;
}

__global__ void cropFromOffsetScanKernel(float* g_out, const float* g_pad, int numAngles, int numRows, int numCols,
                                         int N_add, bool padOnLeft) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= numAngles || j >= numRows || k >= numCols) return;

    const int numColsPad = numCols + N_add;
    const uint64 row_in = (uint64(i) * numRows + j) * numColsPad;
    const uint64 row_out = (uint64(i) * numRows + j) * numCols;
    const int src_k = padOnLeft ? (k + N_add) : k;
    g_out[row_out + k] = g_pad[row_in + src_k];
}

float* allocOffsetScanPad_GPU(parameters* params, int& N_add, bool& padOnLeft) {
    N_add = zeroPadForOffsetScanCols(params, padOnLeft);
    if (N_add <= 0) return NULL;

    const int numColsPad = params->numCols + N_add;
    const size_t nbytes = size_t(params->numAngles) * params->numRows * numColsPad * sizeof(float);
    return (float*)c10::cuda::CUDACachingAllocator::raw_alloc(nbytes);
}

void cropFromOffsetScan_GPU(float* g_out, const float* g_pad, parameters* params, int N_add, bool padOnLeft) {
    if (g_out == NULL || g_pad == NULL || N_add <= 0) return;

    dim3 dimBlock(32, 8, 1);
    dim3 dimGrid((params->numCols + dimBlock.x - 1) / dimBlock.x, (params->numRows + dimBlock.y - 1) / dimBlock.y,
                 params->numAngles);
    cropFromOffsetScanKernel<<<dimGrid, dimBlock>>>(g_out, g_pad, params->numAngles, params->numRows, params->numCols,
                                                    N_add, padOnLeft);
}

void freeOffsetScanPad(float* g_pad) {
    if (g_pad != NULL) c10::cuda::CUDACachingAllocator::raw_delete(g_pad);
}