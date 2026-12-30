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
// Filtering class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////
#include <c10/cuda/CUDAGuard.h>
#include <pybind11/stl.h>
#include <torch/extension.h>

#include <tuple>

#include "../include/filtered_backprojection.h"
#include "../include/fleet_torch_utils.h"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_FLOAT(x) TORCH_CHECK(x.scalar_type() == torch::kFloat32, #x " must be float32")

torch::Tensor filtering_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                                bool adjoint = false) {
    CHECK_CUDA(projection);
    CHECK_CUDA(phis);
    TORCH_CHECK(phis.device() == projection.device(), "phis and projection must be on the same CUDA device");
    c10::cuda::CUDAGuard device_guard(projection.device());
    CHECK_FLOAT(projection);
    CHECK_FLOAT(phis);
    TORCH_CHECK(projection.dim() == 3 || projection.dim() == 4, "projection must be 3D [A, R, C] or 4D [B, A, R, C]");

    projection = projection.contiguous();
    phis = phis.contiguous();

    params->phis = phis.data_ptr<float>();
    filteredBackprojection fbp;

    if (projection.dim() == 3) {
        TORCH_CHECK(projection.size(0) == params->numAngles && projection.size(1) == params->numRows &&
                        projection.size(2) == params->numCols,
                    "projection shape does not match configured (numAngles, numRows, numCols)");

        const bool valid = fbp.filterProjections(projection.data_ptr<float>(), params, adjoint);
        params->phis = NULL;
        TORCH_CHECK(valid, "filterProjections failed");
        return projection;
    }

    // 4D batch: [B, numAngles, numRows, numCols]
    const int64_t batch = projection.size(0);
    TORCH_CHECK(projection.size(1) == params->numAngles && projection.size(2) == params->numRows &&
                    projection.size(3) == params->numCols,
                "projection shape does not match configured (B, numAngles, numRows, numCols)");

    for (int64_t b = 0; b < batch; ++b) {
        if (!fbp.filterProjections(projection[b].data_ptr<float>(), params, adjoint)) {
            params->phis = NULL;
            TORCH_CHECK(false, "filterProjections failed");
        }
    }

    params->phis = NULL;
    return projection;
}

torch::Tensor filtering(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                        std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                        std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                        std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                        int detectorType, bool adjoint = false) {
    parameters params = unpack_parameters(phis, proj_shape, detector_size, vol_shape, voxel_size, center, geometry_dist,
                                          offset, geometry, detectorType);
    return filtering_backend(projection, phis, &params, adjoint);
}
