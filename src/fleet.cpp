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
// FLEET class implementation for standalone GPU library
////////////////////////////////////////////////////////////////////////////////

#include <pybind11/stl.h>
#include <torch/extension.h>

#include <atomic>
#include <tuple>

#include "../include/filtered_backprojection.h"
#include "../include/fleet_defines.h"
#include "../include/parameters.h"

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) \
    CHECK_CUDA(x);     \
    CHECK_CONTIGUOUS(x)

// Function declarations from other files
torch::Tensor fbp_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                          torch::Tensor outputVolume = torch::Tensor());
torch::Tensor fbp_adjoint_backend(torch::Tensor grad_volume, torch::Tensor phis, parameters* params);
torch::Tensor backproj_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                               torch::Tensor outputVolume = torch::Tensor(), bool doWeight = true);
torch::Tensor filtering_backend(torch::Tensor projection, torch::Tensor phis, parameters* params,
                                bool adjoint = false);
torch::Tensor project_backend(torch::Tensor volume, torch::Tensor phis, parameters* params,
                              torch::Tensor outputProjection = torch::Tensor(), bool doWeight = false);

torch::Tensor fbp(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                  std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                  std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                  std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                  int detectorType);
torch::Tensor fbp_adjoint(torch::Tensor grad_volume, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                          std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                          std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                          std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                          int detectorType);

torch::Tensor filtering(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                        std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                        std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                        std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                        int detectorType, bool adjoint = false);

torch::Tensor backproj(torch::Tensor projection, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                       std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                       std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                       std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                       int detectorType, bool doWeight = true);

torch::Tensor project(torch::Tensor volume, torch::Tensor phis, std::tuple<int, int, int> proj_shape,
                      std::tuple<float, float> detector_size, std::tuple<int, int, int> vol_shape,
                      std::tuple<float, float> voxel_size, std::tuple<float, float> center,
                      std::tuple<float, float> geometry_dist, std::tuple<float, float, float> offset, int geometry,
                      int detectorType, bool doWeight = false);

class Projector {
   public:
    parameters params;
    torch::Tensor phis;
    torch::Tensor volume;

    Projector() { params.initialize(); }

    void set_conebeam(int numAngles, int numRows, int numCols, float pixelHeight, float pixelWidth, float centerRow,
                      float centerCol, float sod, float sdd, std::string detectorType = "flat") {
        params.numAngles = numAngles;
        params.numRows = numRows;
        params.numCols = numCols;
        params.pixelHeight = pixelHeight;
        params.pixelWidth = pixelWidth;
        params.centerRow = centerRow;
        params.centerCol = centerCol;
        params.sod = sod;
        params.sdd = sdd;
        params.geometry = parameters::CONE;
        if (detectorType == "curved")
            params.detectorType = parameters::CURVED;
        else
            params.detectorType = parameters::FLAT;
    }

    void set_fanbeam(int numAngles, int numRows, int numCols, float pixelHeight, float pixelWidth, float centerRow,
                     float centerCol, float sod, float sdd, std::string detectorType = "flat") {
        params.numAngles = numAngles;
        params.numRows = numRows;
        params.numCols = numCols;
        params.pixelHeight = pixelHeight;
        params.pixelWidth = pixelWidth;
        params.centerRow = centerRow;
        params.centerCol = centerCol;
        params.sod = sod;
        params.sdd = sdd;
        params.geometry = parameters::FAN;
        if (detectorType == "curved")
            params.detectorType = parameters::CURVED;
        else
            params.detectorType = parameters::FLAT;
    }

    void set_parallelbeam(int numAngles, int numRows, int numCols, float pixelHeight, float pixelWidth, float centerRow,
                          float centerCol) {
        params.numAngles = numAngles;
        params.numRows = numRows;
        params.numCols = numCols;
        params.pixelHeight = pixelHeight;
        params.pixelWidth = pixelWidth;
        params.centerRow = centerRow;
        params.centerCol = centerCol;
        params.geometry = parameters::PARALLEL;
    }

    void set_volume(int numZ, int numY, int numX, float voxelHeight, float voxelWidth, float offsetZ = 0.0f,
                    float offsetY = 0.0f, float offsetX = 0.0f, std::string device = "cuda:0") {
        params.numZ = numZ;
        params.numY = numY;
        params.numX = numX;
        params.voxelHeight = voxelHeight;
        params.voxelWidth = voxelWidth;
        params.offsetZ = offsetZ;
        params.offsetY = offsetY;
        params.offsetX = offsetX;

        // Pre-allocate volume buffer
        int numZ_padded = ((params.numZ + NUM_S - 1) / NUM_S) * NUM_S;
        auto options = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        volume = torch::zeros({numZ_padded, params.numY, params.numX}, options);
    }

    void clear_volume() { volume = torch::Tensor(); }

    void set_projector(std::string engineTypeStr) {
        if (engineTypeStr == "SF")
            params.engineType = parameters::SF;
        else
            params.engineType = parameters::VD;
    }

    void set_accuracy(float accurately) { params.accurately = accurately; }

    void do_offsetScan(bool aFlag = true) { params.offsetScan = aFlag; }

    void do_extrapolation(bool aFlag = true) { params.doExtrapolation = aFlag; }

    std::string summary() { return params.summary(); }

    void set_angles(torch::Tensor phis) {
        this->phis = phis;
        _update_angle_params(phis);
    }

    torch::Tensor fbp(torch::Tensor projection, torch::Tensor phis, bool reuse_buffer = false) {
        torch::Tensor buf = reuse_buffer ? this->volume : torch::Tensor();
        if (phis.numel() == 0) {
            if (this->phis.numel() == 0) {
                throw std::runtime_error("phis must be set before or during fbp call");
            }
            return fbp_backend(projection, this->phis, &params, buf);
        }
        _update_angle_params(phis);
        return fbp_backend(projection, phis, &params, buf);
    }

    torch::Tensor fbp_adjoint(torch::Tensor grad_volume, torch::Tensor phis) {
        if (phis.numel() == 0) {
            if (this->phis.numel() == 0) {
                throw std::runtime_error("phis must be set before or during fbp_adjoint call");
            }
            return fbp_adjoint_backend(grad_volume, this->phis, &params);
        }
        _update_angle_params(phis);
        return fbp_adjoint_backend(grad_volume, phis, &params);
    }

    torch::Tensor backproj(torch::Tensor projection, torch::Tensor phis, bool reuse_buffer = false,
                           bool do_weight = true) {
        torch::Tensor buf = reuse_buffer ? this->volume : torch::Tensor();
        if (phis.numel() == 0) {
            if (this->phis.numel() == 0) {
                throw std::runtime_error("phis must be set before or during backproj call");
            }
            return backproj_backend(projection, this->phis, &params, buf, do_weight);
        }
        _update_angle_params(phis);
        return backproj_backend(projection, phis, &params, buf, do_weight);
    }

    torch::Tensor project(torch::Tensor volume, torch::Tensor phis, bool do_weight = false) {
        if (phis.numel() == 0) {
            if (this->phis.numel() == 0) {
                throw std::runtime_error("phis must be set before or during project call");
            }
            return project_backend(volume, this->phis, &params, torch::Tensor(), do_weight);
        }
        _update_angle_params(phis);
        return project_backend(volume, phis, &params, torch::Tensor(), do_weight);
    }

    torch::Tensor filtering(torch::Tensor projection, torch::Tensor phis, bool adjoint = false) {
        if (phis.numel() == 0) {
            if (this->phis.numel() == 0) {
                throw std::runtime_error("phis must be set before or during filtering call");
            }
            return filtering_backend(projection, this->phis, &params, adjoint);
        }
        _update_angle_params(phis);
        return filtering_backend(projection, phis, &params, adjoint);
    }

   private:
    void _update_angle_params(torch::Tensor phis) {
        static std::atomic<uint64_t> next_phis_version{1};
        if (phis.numel() > 0) {
            params.numAngles = phis.size(0);
            params.phi_start = phis[0].item<float>();
            params.phi_end = phis[params.numAngles - 1].item<float>();
            params.angularRange = std::abs(params.phi_end - params.phi_start + params.T_phi());
            params.phis_version = next_phis_version.fetch_add(1, std::memory_order_relaxed);
        }
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fbp", &fbp, "Run FLEET FBP on GPU and return volume");
    m.def("fbp_adjoint", &fbp_adjoint, "Run FLEET FBP adjoint on GPU and return projection gradient");
    m.def("filtering", &filtering, "Run FLEET Filtering on GPU", pybind11::arg("projection"), pybind11::arg("phis"),
          pybind11::arg("proj_shape"), pybind11::arg("detector_size"), pybind11::arg("vol_shape"),
          pybind11::arg("voxel_size"), pybind11::arg("center"), pybind11::arg("geometry_dist"), pybind11::arg("offset"),
          pybind11::arg("geometry"), pybind11::arg("detectorType"), pybind11::arg("adjoint") = false);
    m.def("backproj", &backproj, "Run FLEET Backprojection on GPU and return volume", pybind11::arg("projection"),
          pybind11::arg("phis"), pybind11::arg("proj_shape"), pybind11::arg("detector_size"),
          pybind11::arg("vol_shape"), pybind11::arg("voxel_size"), pybind11::arg("center"),
          pybind11::arg("geometry_dist"), pybind11::arg("offset"), pybind11::arg("geometry"),
          pybind11::arg("detectorType"), pybind11::arg("do_weight") = true);
    m.def("project", &project, "Run FLEET Projection on GPU and return projection", pybind11::arg("volume"),
          pybind11::arg("phis"), pybind11::arg("proj_shape"), pybind11::arg("detector_size"),
          pybind11::arg("vol_shape"), pybind11::arg("voxel_size"), pybind11::arg("center"),
          pybind11::arg("geometry_dist"), pybind11::arg("offset"), pybind11::arg("geometry"),
          pybind11::arg("detectorType"), pybind11::arg("do_weight") = false);

    pybind11::class_<Projector>(m, "Projector")
        .def(pybind11::init<>())
        .def("set_conebeam", &Projector::set_conebeam, pybind11::arg("numAngles"), pybind11::arg("numRows"),
             pybind11::arg("numCols"), pybind11::arg("pixelHeight"), pybind11::arg("pixelWidth"),
             pybind11::arg("centerRow"), pybind11::arg("centerCol"), pybind11::arg("sod"), pybind11::arg("sdd"),
             pybind11::arg("detectorType") = "flat")

        .def("set_fanbeam", &Projector::set_fanbeam, pybind11::arg("numAngles"), pybind11::arg("numRows"),
             pybind11::arg("numCols"), pybind11::arg("pixelHeight"), pybind11::arg("pixelWidth"),
             pybind11::arg("centerRow"), pybind11::arg("centerCol"), pybind11::arg("sod"), pybind11::arg("sdd"),
             pybind11::arg("detectorType") = "flat")

        .def("set_parallelbeam", &Projector::set_parallelbeam, pybind11::arg("numAngles"), pybind11::arg("numRows"),
             pybind11::arg("numCols"), pybind11::arg("pixelHeight"), pybind11::arg("pixelWidth"),
             pybind11::arg("centerRow"), pybind11::arg("centerCol"))

        .def("set_volume", &Projector::set_volume, pybind11::arg("numZ"), pybind11::arg("numY"), pybind11::arg("numX"),
             pybind11::arg("voxelHeight"), pybind11::arg("voxelWidth"), pybind11::arg("offsetZ") = 0.0f,
             pybind11::arg("offsetY") = 0.0f, pybind11::arg("offsetX") = 0.0f, pybind11::arg("device") = "cuda:0")
        .def("clear_volume", &Projector::clear_volume)

        .def("set_projector", &Projector::set_projector, pybind11::arg("engineTypeStr"))
        .def("set_accuracy", &Projector::set_accuracy, pybind11::arg("accurately"))
        .def("do_offsetScan", &Projector::do_offsetScan, pybind11::arg("aFlag") = true)
        .def("do_extrapolation", &Projector::do_extrapolation, pybind11::arg("aFlag") = true)
        .def("summary", &Projector::summary)
        .def("__str__", &Projector::summary)

        .def("set_angles", &Projector::set_angles, pybind11::arg("phis"))
        .def("fbp", &Projector::fbp, pybind11::arg("projection"), pybind11::arg("phis"),
             pybind11::arg("reuse_buffer") = false)
        .def(
            "fbp",
            [](Projector& p, torch::Tensor projection, bool reuse_buffer) {
                return p.fbp(projection, torch::Tensor(), reuse_buffer);
            },
            pybind11::arg("projection"), pybind11::arg("reuse_buffer") = false)
        .def("fbp_adjoint", &Projector::fbp_adjoint, pybind11::arg("grad_volume"), pybind11::arg("phis"))
        .def(
            "fbp_adjoint",
            [](Projector& p, torch::Tensor grad_volume) { return p.fbp_adjoint(grad_volume, torch::Tensor()); },
            pybind11::arg("grad_volume"))

        .def("backproj", &Projector::backproj, pybind11::arg("projection"), pybind11::arg("phis"),
             pybind11::arg("reuse_buffer") = false, pybind11::arg("do_weight") = true)
        .def(
            "backproj",
            [](Projector& p, torch::Tensor projection, bool reuse_buffer, bool do_weight) {
                return p.backproj(projection, torch::Tensor(), reuse_buffer, do_weight);
            },
            pybind11::arg("projection"), pybind11::arg("reuse_buffer") = false, pybind11::arg("do_weight") = true)

        .def("project", &Projector::project, pybind11::arg("volume"), pybind11::arg("phis"),
             pybind11::arg("do_weight") = false)
        .def(
            "project",
            [](Projector& p, torch::Tensor volume, bool do_weight) {
                return p.project(volume, torch::Tensor(), do_weight);
            },
            pybind11::arg("volume"), pybind11::arg("do_weight") = false)

        .def("filtering", &Projector::filtering, pybind11::arg("projection"), pybind11::arg("phis"),
             pybind11::arg("adjoint") = false)
        .def(
            "filtering",
            [](Projector& p, torch::Tensor projection, bool adjoint) {
                return p.filtering(projection, torch::Tensor(), adjoint);
            },
            pybind11::arg("projection"), pybind11::arg("adjoint") = false);
}
