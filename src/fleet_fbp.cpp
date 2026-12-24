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
// FBP class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <tuple>

#include "../include/filtered_backprojection.h"
#include "../include/fleet_defines.h"
#include "../include/parameters.h"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)

torch::Tensor fbp_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                          torch::Tensor outputVolume) {
    CHECK_INPUT(projection);
    CHECK_INPUT(phis);
    TORCH_CHECK(projection.dim() == 3 && projection.size(0) == params->numAngles &&
                    projection.size(1) == params->numRows && projection.size(2) == params->numCols,
                "projection shape does not match configured (numAngles, numRows, numCols)");

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(projection.device());
    int numZ_padded = ((params->numZ + NUM_SLICES_PER_THREAD - 1) / NUM_SLICES_PER_THREAD) * NUM_SLICES_PER_THREAD;

    torch::Tensor volume;
    if (outputVolume.defined() && outputVolume.is_cuda() && outputVolume.is_contiguous() &&
        outputVolume.dim() == 3 && outputVolume.size(0) == numZ_padded && outputVolume.size(1) == params->numY &&
        outputVolume.size(2) == params->numX) {
        volume = outputVolume;
    } else {
        volume = torch::empty({numZ_padded, params->numY, params->numX}, options);
    }

    params->phis = phis.data_ptr<float>();

    // 3. Execute FBP
    filteredBackprojection fbp;
    const bool ok = fbp.execute(projection.data_ptr<float>(), volume.data_ptr<float>(), params);

    // Safety: ensure parameters object doesn't try to free external pointers
    params->phis = NULL;
    TORCH_CHECK(ok, "fbp failed");

    // Return only the valid z-slices (trim the padding)
    return volume.slice(0, 0, params->numZ);
}

// C++ interface
torch::Tensor fbp(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                  std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                  std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                  std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                  int detectorType) {
    parameters params = unpack_parameters(phis, proj_shape, detector_size, vol_shape, voxel_size, center, geometry_dist,
                                          offset, geometry, detectorType);
    return fbp_backend(projection, phis, &params, torch::Tensor());
}
