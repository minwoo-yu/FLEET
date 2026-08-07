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
// Filtering class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <tuple>

#include "../include/filtered_backprojection.h"
#include "../include/parameters.h"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)

torch::Tensor filtering_backend(torch::Tensor projection, torch::Tensor phis, parameters* params) {
    CHECK_INPUT(projection);
    CHECK_INPUT(phis);

    params->phis = phis.data_ptr<float>();
    // params->phi_start, params->phi_end, params->angularRange are now expected to be pre-calculated

    filteredBackprojection fbp;
    if (fbp.filterProjections(projection.data_ptr<float>(), NULL, params) == false)
        printf("Error: filterProjections failed\n");

    // Safety: ensure parameters object doesn't try to free external pointers
    params->phis = NULL;

    return projection;
}

torch::Tensor filtering(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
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

    params.geometry = geometry;
    params.detectorType = detectorType;
    params.sod = sod;
    params.sdd = sdd;
    params.numAngles = numAngles;
    params.numRows = numRows;
    params.numCols = numCols;
    params.pixelHeight = pixelHeight;
    params.pixelWidth = pixelWidth;
    params.voxelWidth = voxelWidth;
    params.centerRow = centerRow;
    params.centerCol = centerCol;
    params.voxelHeight = voxelHeight;
    params.numZ = numZ;
    params.numY = numY;
    params.numX = numX;
    params.offsetX = offsetX;
    params.offsetY = offsetY;
    params.offsetZ = offsetZ;

    if (phis.numel() > 0) {
        params.phi_start = phis[0].item<float>();
        params.phi_end = phis[params.numAngles - 1].item<float>();
        params.angularRange = std::abs(params.phi_end - params.phi_start + params.T_phi());
    }

    return filtering_backend(projection, phis, &params);
}
