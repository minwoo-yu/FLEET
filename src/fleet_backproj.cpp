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
// Backprojection class implementation for standalone GPU library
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

torch::Tensor backproj_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                               torch::Tensor outputVolume = torch::Tensor(), bool doWeight = true) {
    CHECK_CUDA(projection);
    CHECK_CUDA(phis);
    TORCH_CHECK(phis.device() == projection.device(), "phis and projection must be on the same CUDA device");
    c10::cuda::CUDAGuard device_guard(projection.device());
    CHECK_FLOAT(projection);
    CHECK_FLOAT(phis);
    TORCH_CHECK(projection.dim() == 3 || projection.dim() == 4, "projection must be 3D [A, R, C] or 4D [B, A, R, C]");

    projection = projection.contiguous();
    phis = phis.contiguous();

    auto options = torch::TensorOptions().dtype(torch::kFloat32).device(projection.device());
    int numZ_padded = ((params->numZ + NUM_S - 1) / NUM_S) * NUM_S;

    params->phis = phis.data_ptr<float>();

    if (projection.dim() == 3) {
        TORCH_CHECK(projection.size(0) == params->numAngles && projection.size(1) == params->numRows &&
                        projection.size(2) == params->numCols,
                    "projection shape does not match configured (numAngles, numRows, numCols)");

        torch::Tensor volume;
        if (outputVolume.defined() && outputVolume.device() == projection.device() && outputVolume.is_contiguous() &&
            outputVolume.dim() == 3 && outputVolume.size(0) == numZ_padded && outputVolume.size(1) == params->numY &&
            outputVolume.size(2) == params->numX) {
            volume = outputVolume;
        } else {
            volume = torch::empty({numZ_padded, params->numY, params->numX}, options);
        }

        const bool valid = backproject_operator(projection.data_ptr<float>(), volume.data_ptr<float>(), params, doWeight);
        params->phis = NULL;
        TORCH_CHECK(valid, "backproject failed");
        return volume.slice(0, 0, params->numZ);
    }

    // 4D batch: [B, numAngles, numRows, numCols] -> [B, numZ, numY, numX]
    const int64_t batch = projection.size(0);
    TORCH_CHECK(projection.size(1) == params->numAngles && projection.size(2) == params->numRows &&
                    projection.size(3) == params->numCols,
                "projection shape does not match configured (B, numAngles, numRows, numCols)");

    torch::Tensor out = torch::empty({batch, params->numZ, params->numY, params->numX}, options);
    if (numZ_padded == params->numZ) {
        for (int64_t b = 0; b < batch; ++b) {
            if (!backproject_operator(projection[b].data_ptr<float>(), out[b].data_ptr<float>(), params, doWeight)) {
                params->phis = NULL;
                TORCH_CHECK(false, "backproject failed");
            }
        }
    } else {
        torch::Tensor scratch = torch::empty({numZ_padded, params->numY, params->numX}, options);
        for (int64_t b = 0; b < batch; ++b) {
            if (!backproject_operator(projection[b].data_ptr<float>(), scratch.data_ptr<float>(), params, doWeight)) {
                params->phis = NULL;
                TORCH_CHECK(false, "backproject failed");
            }
            out[b].copy_(scratch.slice(0, 0, params->numZ));
        }
    }

    params->phis = NULL;
    return out;
}

// C++ interface
torch::Tensor backproj(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                       std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                       std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                       std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                       int detectorType, bool doWeight = true) {
    parameters params = unpack_parameters(phis, proj_shape, detector_size, vol_shape, voxel_size, center, geometry_dist,
                                          offset, geometry, detectorType);
    return backproj_backend(projection, phis, &params, torch::Tensor(), doWeight);
}
