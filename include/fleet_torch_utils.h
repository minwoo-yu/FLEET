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
// PyTorch-specific parameter unpacking helpers
////////////////////////////////////////////////////////////////////////////////

#ifndef __FLEET_TORCH_UTILS_H
#define __FLEET_TORCH_UTILS_H

#include <torch/extension.h>

#include <tuple>

#include "parameters.h"

inline parameters unpack_parameters(const torch::Tensor& phis, const std::tuple<int, int, int>& proj_shape,
                                    const std::tuple<float, float>& detector_size,
                                    const std::tuple<int, int, int>& vol_shape,
                                    const std::tuple<float, float>& voxel_size, const std::tuple<float, float>& center,
                                    const std::tuple<float, float>& geometry_dist,
                                    const std::tuple<float, float, float>& offset, int geometry, int detectorType) {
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
    return params;
}

#endif
