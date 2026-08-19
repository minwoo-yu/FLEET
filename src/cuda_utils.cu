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
// basic CUDA operations
////////////////////////////////////////////////////////////////////////////////
#include <c10/cuda/CUDACachingAllocator.h>
#include <stdio.h>
#include <string.h>
#include <list>
#include <mutex>
#include <string>
#include <unordered_map>

#include "../include/cuda_utils.h"

namespace {
static std::unordered_map<std::string, TextureCacheEntry> g_texture_cache;
static std::list<std::string> g_texture_order;
static std::mutex g_texture_mutex;
static const int MAX_TEXTURE_CACHE_SIZE = 64;
}

cudaArray* backproj_texture_chunk(const int4& N_g_chunk, bool doExtrapolation,
                                               cudaTextureObject_t& d_data_txt) {
    char key_buf[128];
    sprintf(key_buf, "proj_%d_%d_%d_%d", N_g_chunk.x, N_g_chunk.y, N_g_chunk.z, (int)doExtrapolation);
    std::string key(key_buf);

    cudaArray* d_data_array = nullptr;
    d_data_txt = 0;

    g_texture_mutex.lock();
    auto it = g_texture_cache.find(key);
    if (it == g_texture_cache.end()) {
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
        texDesc.addressMode[0] = doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;
        texDesc.addressMode[1] = doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;
        texDesc.addressMode[2] = doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;

        cudaCreateTextureObject(&d_data_txt, &resDesc, &texDesc, nullptr);

        TextureCacheEntry entry;
        entry.d_array = d_data_array;
        entry.d_tex = d_data_txt;
        entry.N = N_g_chunk;
        entry.useExtrapolation = doExtrapolation;
        g_texture_cache[key] = entry;
        g_texture_order.push_back(key);

        if (g_texture_order.size() > MAX_TEXTURE_CACHE_SIZE) {
            g_texture_cache.extract(g_texture_order.front()).mapped().clear();
            g_texture_order.pop_front();
        }
    } else {
        d_data_array = it->second.d_array;
        d_data_txt = it->second.d_tex;
    }
    g_texture_mutex.unlock();
    return d_data_array;
}

__global__ void computeTrigKernel(const float* phis, float2* phis_trig, int numAngles, int numAnglesPadded) {
    int l = blockIdx.x * blockDim.x + threadIdx.x;
    if (l < numAnglesPadded) {
        if (l < numAngles) {
            float s, c;
            __sincosf(phis[l], &s, &c);
            phis_trig[l] = make_float2(s, c);
        } else {
            phis_trig[l] = make_float2(0.0f, 1.0f);
        }
    }
}

float2* get_phis_trig(const float* dev_phis, int numAngles) {
    int numAnglesPadded = ((numAngles + PHIS_TILE - 1) / PHIS_TILE) * PHIS_TILE;
    float2* dev_phis_trig = (float2*)c10::cuda::CUDACachingAllocator::raw_alloc(numAnglesPadded * sizeof(float2));
    computeTrigKernel<<<(numAnglesPadded + 255) / 256, 256>>>(dev_phis, dev_phis_trig, numAngles, numAnglesPadded);
    return dev_phis_trig;
}

__global__ void equalKernel(float* lhs, const float* rhs, const int3 dim) {
    const int ix = threadIdx.x + blockIdx.x * blockDim.x;
    const int iy = threadIdx.y + blockIdx.y * blockDim.y;
    const int iz = threadIdx.z + blockIdx.z * blockDim.z;

    if (ix >= dim.x || iy >= dim.y || iz >= dim.z) return;

    const uint64 ind = uint64(iz) * uint64(dim.x * dim.y) + uint64(iy * dim.x + ix);
    lhs[ind] = rhs[ind];
}

dim3 setBlockSize(int3 N) {
    dim3 dimBlock(8, 8, 8);
    if (N.z < 8) {
        dimBlock.x = 16;
        dimBlock.y = 16;
        dimBlock.z = 1;
    } else if (N.y < 8) {
        dimBlock.x = 16;
        dimBlock.y = 1;
        dimBlock.z = 16;
    } else if (N.x < 8) {
        dimBlock.x = 1;
        dimBlock.y = 16;
        dimBlock.z = 16;
    }
    return dimBlock;
}

dim3 setGridSize(int3 N, dim3 dimBlock) {
    dim3 dimGrid(int(ceil(double(N.x) / double(dimBlock.x))), int(ceil(double(N.y) / double(dimBlock.y))),
                 int(ceil(double(N.z) / double(dimBlock.z))));
    return dimGrid;
}

dim3 setBlockSize(int4 N) { return setBlockSize(make_int3(N.x, N.y, N.z)); }

dim3 setGridSize(int4 N, dim3 dimBlock) { return setGridSize(make_int3(N.x, N.y, N.z), dimBlock); }

cudaArray* loadTexture(cudaTextureObject_t& tex_object, float* dev_data, const int4 N_txt, bool useExtrapolation,
                       bool useLinearInterpolation) {
    int3 N3 = make_int3(N_txt.x, N_txt.y, N_txt.z);
    return loadTexture(tex_object, dev_data, N3, useExtrapolation, useLinearInterpolation);
}

// In my implementation, I use 2D layered for < 2048 projection views
cudaArray* loadTexture(cudaTextureObject_t& tex_object, float* dev_data, const int3 N_txt, bool useExtrapolation,
                       bool useLinearInterpolation) {
    if (dev_data == nullptr) return nullptr;
    cudaArray* d_data_array = nullptr;
    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
    if (cudaMalloc3DArray(&d_data_array, &channelDesc, make_cudaExtent(N_txt.z, N_txt.y, N_txt.x), cudaArrayLayered) !=
        cudaSuccess)
        // if (cudaMalloc3DArray(&d_data_array, &channelDesc, make_cudaExtent(N_txt.z, N_txt.y, N_txt.x), 0) !=
        // cudaSuccess)
        return nullptr;

    cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = (cudaArray_t)d_data_array;

    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = false;

    if (useExtrapolation) {
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.addressMode[2] = cudaAddressModeClamp;
    } else {
        texDesc.addressMode[0] = cudaAddressModeBorder;
        texDesc.addressMode[1] = cudaAddressModeBorder;
        texDesc.addressMode[2] = cudaAddressModeBorder;
    }

    if (useLinearInterpolation)
        texDesc.filterMode = cudaFilterModeLinear;
    else
        texDesc.filterMode = cudaFilterModePoint;

    if (cudaCreateTextureObject(&tex_object, &resDesc, &texDesc, nullptr) != cudaSuccess) {
        cudaFreeArray(d_data_array);
        return nullptr;
    }

    cudaMemcpy3DParms cudaparams = {0};
    cudaparams.extent = make_cudaExtent(N_txt.z, N_txt.y, N_txt.x);
    cudaparams.kind = cudaMemcpyDeviceToDevice;
    cudaparams.srcPos = make_cudaPos(0, 0, 0);
    cudaparams.srcPtr =
        make_cudaPitchedPtr(dev_data, (size_t)N_txt.z * sizeof(float), (size_t)N_txt.z, (size_t)N_txt.y);
    cudaparams.dstArray = (cudaArray_t)d_data_array;
    if (cudaMemcpy3D(&cudaparams) != cudaSuccess) {
        cudaFreeArray(d_data_array);
        cudaDestroyTextureObject(tex_object);
        return nullptr;
    }
    return d_data_array;
}

bool setProjectionParams(parameters* params, int4& N, float4& T, float4& startVals, bool doNormalize) {
    if (params == NULL) return false;
    N.x = params->numAngles;
    N.y = params->numRows;
    N.z = params->numCols;
    T.x = (float)params->T_phi();
    T.y = params->pixelHeight;
    T.z = params->pixelWidth;
    startVals.x = (float)params->phi_0();
    startVals.y = (float)params->v_0();
    startVals.z = (float)params->u_0();

    if (params->geometry == parameters::CONE) {
        N.w = params->numAngles;
        T.w = params->helicalPitch;
        startVals.w = params->z_source_offset;
    } else {
        N.w = params->numAngles;
        T.w = 0.0f;
        startVals.w = 0.0f;
    }

    if (params->geometry == parameters::CONE && params->detectorType == parameters::CURVED) {
        T.z = atanf(T.z / params->sdd);
        if (doNormalize) {
            T.y /= params->sdd;
            startVals.y /= params->sdd;
        }
    } else if (doNormalize) {
        if (params->geometry == parameters::CONE) {
            T.y /= params->sdd;
            startVals.y /= params->sdd;
            T.z /= params->sdd;
            startVals.z /= params->sdd;
        } else if (params->geometry == parameters::FAN) {
            T.z /= params->sdd;
            startVals.z /= params->sdd;
        }
    }
    return true;
}

bool setVolumeParams(parameters* params, int4& N, float4& T, float4& startVals) {
    if (params == NULL) return false;
    N.x = params->numX;
    N.y = params->numY;
    N.z = params->numZ;
    T.x = params->voxelWidth;
    T.y = params->voxelWidth;
    T.z = params->voxelHeight;
    startVals.x = (float)params->x_0();
    startVals.y = (float)params->y_0();
    startVals.z = (float)params->z_0();
    return true;
}

cudaError_t equal(float* dev_lhs, const float* dev_rhs, const int3 N, int whichGPU) {
    cudaSetDevice(0);
    dim3 dimBlock = setBlockSize(N);
    dim3 dimGrid = setGridSize(N, dimBlock);
    equalKernel<<<dimGrid, dimBlock>>>(dev_lhs, dev_rhs, N);
    return cudaPeekAtLastError();
}