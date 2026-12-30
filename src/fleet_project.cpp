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
// Forward projection implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <tuple>

#include "../include/fleet_defines.h"
#include "../include/fleet_torch_utils.h"
#include "../include/operators.cuh"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_FLOAT(x) TORCH_CHECK(x.scalar_type() == torch::kFloat32, #x " must be float32")

torch::Tensor project_backend(torch::Tensor volume, torch::Tensor phis, parameters* params,
                              torch::Tensor outputProjection = torch::Tensor(), bool doWeight = false) {
    CHECK_CUDA(volume);
    CHECK_CUDA(phis);
    TORCH_CHECK(phis.device() == volume.device(), "phis and volume must be on the same CUDA device");
    c10::cuda::CUDAGuard device_guard(volume.device());
    CHECK_FLOAT(volume);
    CHECK_FLOAT(phis);
    TORCH_CHECK(volume.dim() == 3 || volume.dim() == 4, "volume must be 3D [Z, Y, X] or 4D [B, Z, Y, X]");

    volume = volume.contiguous();
    phis = phis.contiguous();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(volume.device());
    params->phis = phis.data_ptr<float>();

    if (volume.dim() == 3) {
        TORCH_CHECK(volume.size(0) == params->numZ && volume.size(1) == params->numY && volume.size(2) == params->numX,
                    "volume shape does not match configured (numZ, numY, numX)");

        torch::Tensor projection;
        if (outputProjection.defined() && outputProjection.device() == volume.device() &&
            outputProjection.is_contiguous() && outputProjection.dim() == 3 &&
            outputProjection.size(0) == params->numAngles && outputProjection.size(1) == params->numRows &&
            outputProjection.size(2) == params->numCols) {
            projection = outputProjection;
        } else {
            projection = torch::empty({params->numAngles, params->numRows, params->numCols}, options);
        }

        const bool valid = project_operator(projection.data_ptr<float>(), volume.data_ptr<float>(), params, doWeight);
        params->phis = NULL;
        TORCH_CHECK(valid, "project failed");
        return projection;
    }

    // 4D batch: [B, Z, Y, X] -> [B, numAngles, numRows, numCols]
    const int64_t batch = volume.size(0);
    TORCH_CHECK(volume.size(1) == params->numZ && volume.size(2) == params->numY && volume.size(3) == params->numX,
                "volume shape does not match configured (B, numZ, numY, numX)");

    torch::Tensor projection = torch::empty({batch, params->numAngles, params->numRows, params->numCols}, options);
    for (int64_t b = 0; b < batch; ++b) {
        if (!project_operator(projection[b].data_ptr<float>(), volume[b].data_ptr<float>(), params, doWeight)) {
            params->phis = NULL;
            TORCH_CHECK(false, "project failed");
        }
    }

    params->phis = NULL;
    return projection;
}

// C++ interface
torch::Tensor project(torch::Tensor volume, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                      std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                      std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                      std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                      int detectorType, bool doWeight = false) {
    parameters params = unpack_parameters(phis, proj_shape, detector_size, vol_shape, voxel_size, center, geometry_dist,
                                          offset, geometry, detectorType);
    return project_backend(volume, phis, &params, torch::Tensor(), doWeight);
}
