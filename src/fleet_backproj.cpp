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
// Backprojection class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <tuple>

#include "../include/fleet_defines.h"
#include "../include/parameters.h"
#include "../include/projectors.h"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)

torch::Tensor backproj_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                              torch::Tensor outputVolume) {
    CHECK_INPUT(projection);
    CHECK_INPUT(phis);

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(projection.device());
    int numZ_padded = ((params->numZ + NUM_SLICES_PER_THREAD - 1) / NUM_SLICES_PER_THREAD) * NUM_SLICES_PER_THREAD;

    torch::Tensor volume;
    if (outputVolume.defined() && outputVolume.size(0) == numZ_padded && outputVolume.size(1) == params->numY &&
        outputVolume.size(2) == params->numX) {
        volume = outputVolume;
    } else {
        volume = torch::zeros({numZ_padded, params->numY, params->numX}, options);
    }

    params->phis = phis.data_ptr<float>();

    // params->phi_start, params->phi_end, params->angularRange are now expected to be pre-calculated

    // 3. Execute Backprojection
    projectors proj;
    proj.backproject(projection.data_ptr<float>(), volume.data_ptr<float>(), params);

    // Safety: ensure parameters object doesn't try to free external pointers
    params->phis = NULL;

    // Return only the valid z-slices (trim the padding)
    return volume.slice(0, 0, params->numZ);
}

// C++ interface
torch::Tensor backproj(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                       std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                       std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                       std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                       int detectorType) {
    parameters params;
    auto [numAngles, numRows, numCols] = proj_shape;
    auto [pixelHeight, pixelWidth] = detector_size;
    auto [numZ, numY, numX] = vol_shape;
    auto [voxelHeight, voxelWidth] = voxel_size;
    auto [centerRow, centerCol] = center;
    auto [sod, sdd] = geometry_dist;
    auto [offsetZ, offsetY, offsetX] = offset;

    params.numAngles = numAngles;
    params.numRows = numRows;
    params.numCols = numCols;
    params.pixelHeight = pixelHeight;
    params.pixelWidth = pixelWidth;
    params.centerRow = centerRow;
    params.centerCol = centerCol;
    params.sod = sod;
    params.sdd = sdd;
    params.numZ = numZ;
    params.numY = numY;
    params.numX = numX;
    params.voxelWidth = voxelWidth;
    params.voxelHeight = voxelHeight;
    params.offsetX = offsetX;
    params.offsetY = offsetY;
    params.offsetZ = offsetZ;
    params.geometry = geometry;
    params.detectorType = detectorType;

    if (phis.numel() > 0) {
        params.phi_start = phis[0].item<float>();
        params.phi_end = phis[params.numAngles - 1].item<float>();
        params.angularRange = std::abs(params.phi_end - params.phi_start + params.T_phi());
    }

    return backproj_backend(projection, phis, &params, torch::Tensor());
}
