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

cudaArray* get_or_create_cached_texture(const std::string& key, cudaExtent extent, unsigned int arrayFlags,
                                        bool doExtrapolation, const int4& N, cudaTextureObject_t& d_data_txt) {
    cudaArray* d_data_array = nullptr;
    d_data_txt = 0;

    std::lock_guard<std::mutex> lock(g_texture_mutex);
    auto it = g_texture_cache.find(key);
    if (it != g_texture_cache.end()) {
        d_data_txt = it->second.d_tex;
        return it->second.d_array;
    }

    cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<float>();
    if (cudaMalloc3DArray(&d_data_array, &channelDesc, extent, arrayFlags) != cudaSuccess) {
        return nullptr;
    }

    cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = (cudaArray_t)d_data_array;

    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.readMode = cudaReadModeElementType;
    texDesc.normalizedCoords = false;
    texDesc.filterMode = cudaFilterModeLinear;
    cudaTextureAddressMode addrMode = doExtrapolation ? cudaAddressModeClamp : cudaAddressModeBorder;
    texDesc.addressMode[0] = addrMode;
    texDesc.addressMode[1] = addrMode;
    texDesc.addressMode[2] = addrMode;

    if (cudaCreateTextureObject(&d_data_txt, &resDesc, &texDesc, nullptr) != cudaSuccess) {
        cudaFreeArray(d_data_array);
        d_data_txt = 0;
        return nullptr;
    }

    TextureCacheEntry entry;
    entry.d_array = d_data_array;
    entry.d_tex = d_data_txt;
    entry.N = N;
    entry.useExtrapolation = doExtrapolation;
    g_texture_cache[key] = entry;
    g_texture_order.push_back(key);

    if (g_texture_order.size() > MAX_TEXTURE_CACHE_SIZE) {
        g_texture_cache.extract(g_texture_order.front()).mapped().clear();
        g_texture_order.pop_front();
    }
    return d_data_array;
}
}  // namespace

cudaArray* backproj_texture_chunk(const int4& N_g_chunk, bool doExtrapolation, cudaTextureObject_t& d_data_txt) {
    char key_buf[128];
    sprintf(key_buf, "proj_%d_%d_%d_%d", N_g_chunk.x, N_g_chunk.y, N_g_chunk.z, (int)doExtrapolation);
    return get_or_create_cached_texture(key_buf, make_cudaExtent(N_g_chunk.z, N_g_chunk.y, N_g_chunk.x),
                                        cudaArrayLayered, doExtrapolation, N_g_chunk, d_data_txt);
}

cudaArray* proj_texture_volume(const int4& N_f, bool isLayered, cudaTextureObject_t& d_data_txt) {
    char key_buf[128];
    sprintf(key_buf, "%s_%d_%d_%d", isLayered ? "vol2d" : "vol3d", N_f.x, N_f.y, N_f.z);
    return get_or_create_cached_texture(key_buf, make_cudaExtent(N_f.x, N_f.y, N_f.z), isLayered ? cudaArrayLayered : 0,
                                        false, N_f, d_data_txt);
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

bool setProjectionParams(parameters* params, int4& N, float4& T, float4& startVals, bool doNormalize) {
    if (params == NULL) return false;
    N.x = params->numAngles;
    N.y = params->numRows;
    N.z = params->numCols;
    N.w = params->numAngles;
    T.x = (float)params->T_phi();
    T.y = params->pixelHeight;
    T.z = params->pixelWidth;
    T.w = (params->geometry == parameters::CONE) ? params->helicalPitch : 0.0f;
    startVals.x = (float)params->phi_0();
    startVals.y = (float)params->v_0();
    startVals.z = (float)params->u_0();
    startVals.w = (params->geometry == parameters::CONE) ? params->z_source_offset : 0.0f;

    if (params->detectorType == parameters::CURVED) {
        T.z = atanf(T.z / params->sdd);
    } else if (doNormalize && params->geometry != parameters::PARALLEL) {
        T.z /= params->sdd;
        startVals.z /= params->sdd;
    }
    if (doNormalize && params->geometry == parameters::CONE) {
        T.y /= params->sdd;
        startVals.y /= params->sdd;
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