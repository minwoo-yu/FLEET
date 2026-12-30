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
// parameters c++ class which defines all the CT geometry and CT volume parameters
////////////////////////////////////////////////////////////////////////////////

#include "../include/parameters.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>

using namespace std;

parameters::parameters() {
    phis = NULL;
    initialize();
}

void parameters::initialize() {
    doExtrapolation = false;
    rampID = 12;
    FBPlowpass = 1.0;
    colShiftFromFilter = 0.0;
    rowShiftFromFilter = 0.0;
    offsetScan = false;
    truncatedScan = false;

    geometry = CONE;
    detectorType = FLAT;
    engineType = SF;
    sod = 0.0;
    sdd = 0.0;
    numRows = 0;
    numCols = 0;
    numAngles = 0;
    pixelHeight = 0.0;
    pixelWidth = 0.0;
    angularRange = 0.0;
    centerRow = 0.0;
    centerCol = 0.0;
    tau = 0.0;
    // tiltAngle = 0.0;
    helicalPitch = 0.0;
    z_source_offset = 0.0;
    // helicalFBPWeight = 0.7;
    accurately = 0.0;
    normalizeConeAndFanCoordinateFunctions = false;
    muCoeff = 0.0;
    rFOVspecified = 0.0;

    numZ = 0;
    numY = 0;
    numX = 0;
    voxelHeight = 0.0;
    voxelWidth = 0.0;
    offsetZ = 0.0;
    offsetY = 0.0;
    offsetX = 0.0;
    phi_start = 0.0;
    phi_end = 0.0;
    phis_version = 0;
}

parameters::parameters(const parameters& other) {
    phis = NULL;
    initialize();
    assign(other);
}

parameters::~parameters() { phis = NULL; }

parameters& parameters::operator=(const parameters& other) {
    if (this != &other) this->assign(other);
    return *this;
}

void parameters::assign(const parameters& other) {
    this->phis = NULL;

    this->doExtrapolation = other.doExtrapolation;
    this->rampID = other.rampID;
    this->FBPlowpass = other.FBPlowpass;
    this->rowShiftFromFilter = other.rowShiftFromFilter;
    this->colShiftFromFilter = other.colShiftFromFilter;
    this->offsetScan = other.offsetScan;
    this->truncatedScan = other.truncatedScan;
    this->muCoeff = other.muCoeff;
    this->geometry = other.geometry;
    this->detectorType = other.detectorType;
    this->engineType = other.engineType;
    this->sod = other.sod;
    this->sdd = other.sdd;
    this->pixelHeight = other.pixelHeight;
    this->pixelWidth = other.pixelWidth;
    this->angularRange = other.angularRange;
    this->numRows = other.numRows;
    this->numCols = other.numCols;
    this->numAngles = other.numAngles;
    this->centerRow = other.centerRow;
    this->centerCol = other.centerCol;
    this->tau = other.tau;
    // this->tiltAngle = other.tiltAngle;
    this->helicalPitch = other.helicalPitch;
    this->z_source_offset = other.z_source_offset;
    this->accurately = other.accurately;
    this->numZ = other.numZ;
    this->numY = other.numY;
    this->numX = other.numX;
    this->voxelHeight = other.voxelHeight;
    this->voxelWidth = other.voxelWidth;
    this->offsetZ = other.offsetZ;
    this->offsetY = other.offsetY;
    this->offsetX = other.offsetX;
    this->phi_start = other.phi_start;
    this->phi_end = other.phi_end;
    this->phis = other.phis;
    this->phis_version = other.phis_version;
    this->normalizeConeAndFanCoordinateFunctions = other.normalizeConeAndFanCoordinateFunctions;
}

float parameters::T_phi() {
    if (numAngles <= 1)
        return float(2.0 * PI);
    else
        return (phi_end - phi_start) / float(numAngles - 1);
}

float parameters::rFOV() {
    if (rFOVspecified > 0.0) {
        float r_max = furthestFromCenter();
        if (r_max > 0.0)
            return min(r_max, rFOVspecified);  // this just helps with chunking calculations
        else
            return rFOVspecified;
    } else if (geometry == PARALLEL) {
        const float c0 = fabsf(col(0)), c1 = fabsf(col(numCols - 1));
        return offsetScan ? max(c0, c1) : min(c0, c1);
    } else if (geometry == FAN || geometry == CONE) {
        float alpha_right = col(0);
        float alpha_left = col(numCols - 1);
        if (detectorType == FLAT) {
            alpha_right = atanf(alpha_right / sdd);
            alpha_left = atanf(alpha_left / sdd);
        }

        const float gamma = atanf(tau / sod);
        const float a0 = fabsf(alpha_right - gamma);
        const float a1 = fabsf(alpha_left - gamma);
        return sod * sinf(offsetScan ? max(a0, a1) : min(a0, a1));
    } else
        return float(1.0e16);
}

float parameters::furthestFromCenter() {
    if (numX <= 0 || numY <= 0 || voxelWidth <= 0.0) return rFOV();
    float x_max = (numX - 1) * voxelWidth + x_0();
    float y_max = (numY - 1) * voxelWidth + y_0();

    const float x0_sq = x_0() * x_0(), xmax_sq = x_max * x_max;
    const float y0_sq = y_0() * y_0(), ymax_sq = y_max * y_max;
    return sqrtf(max({x0_sq + y0_sq, xmax_sq + y0_sq, x0_sq + ymax_sq, xmax_sq + ymax_sq}));
}

bool parameters::allDefined(bool doPrint) { return geometryDefined(doPrint) & volumeDefined(doPrint); }

bool parameters::geometryDefined(bool doPrint) {
    if (geometry != CONE && geometry != PARALLEL && geometry != FAN) {
        if (doPrint) printf("Error: CT geometry type not defined!\n");
        return false;
    }
    if (numCols <= 0 || numRows <= 0 || numAngles <= 0 || pixelWidth <= 0.0 || pixelHeight <= 0.0) {
        if (doPrint) printf("Error: detector pixel sizes and number of data elements must be positive\n");
        return false;
    }
    if (angularRange == 0.0 && phis == NULL) {
        if (doPrint) printf("Error: projection angles not defined\n");
        return false;
    }
    if (geometry == CONE || geometry == FAN) {
        if (sod <= 0.0 || sdd <= sod) {
            if (doPrint)
                printf("Error: sod and sdd must be positive for fan- and cone-beam geometries (%f, %f)\n", sod, sdd);
            return false;
        }
    }
    return true;
}

bool parameters::volumeDefined(bool doPrint) {
    if (numX <= 0 || numY <= 0 || numZ <= 0 || voxelWidth <= 0.0 || voxelHeight <= 0.0) {
        if (doPrint) {
            printf("numZ = %d voxelHeight = %f\n", numZ, voxelHeight);
            printf("Error: volume voxel sizes and number of data elements must be positive\n");
        }
        return false;
    } else {
        if (geometry == PARALLEL || geometry == FAN) {
            if (voxelHeight != pixelHeight) {
                if (doPrint) {
                    printf(
                        "Error: for parallel and fan-beam data volume voxel height must equal detector pixel "
                        "height!\n");
                    printf("Please modify either the detector pixel height or the voxel height so they match!\n");
                }
                return false;
            }
            if (numRows != numZ) {
                if (doPrint) printf("Error: for parallel and fan-beam data numZ == numRows!\n");
                return false;
            }
            offsetZ = 0.0;
        }
        return true;
    }
}

std::string parameters::summary() {
    std::string out;
    char buf[256];
    auto append = [&](const char* fmt, auto... args) {
        int n = snprintf(buf, sizeof(buf), fmt, args...);
        if (n > 0) out.append(buf, std::min<size_t>(n, sizeof(buf) - 1));
    };

    const char* det_str = (detectorType == CURVED) ? "curved" : "flat";
    if (geometry == CONE)
        append("======== CT Cone-Beam Geometry (%s) ========\n", det_str);
    else if (geometry == FAN)
        append("======== CT Fan-Beam Geometry (%s) ========\n", det_str);
    else if (geometry == PARALLEL)
        out += "======== CT Parallel-Beam Geometry ========\n";
    else
        out += "======== CT Geometry (undefined) ========\n";

    append("Projection (angles, rows, cols): %d x %d x %d\n", numAngles, numRows, numCols);
    if (numAngles >= 2 && angularRange > 0.0f) {
        constexpr float rad2deg = 180.0f / float(PI);
        const float step_deg = T_phi() * rad2deg;
        const float range_deg = ((step_deg < 0.0f) ? -angularRange : angularRange) * rad2deg;
        append("Angular range: %.2f deg (%.2f -> %.2f deg, step %.4g deg)\n", range_deg, phi_start * rad2deg,
               phi_end * rad2deg, step_deg);
    }
    append("Detector pixel (row, col): %g x %g mm  |  center: (%g, %g)\n", pixelHeight, pixelWidth, centerRow,
           centerCol);
    if (geometry == CONE || geometry == FAN) {
        append("SOD / SDD: %g / %g mm", sod, sdd);
        if (numCols > 0 && pixelWidth > 0.0f && sod > 0.0f && sdd > 0.0f) append("  |  rFOV: %.2f mm", rFOV());
        if (tau != 0.0f) append("  |  tau: %g mm", tau);
        out += "\n";
    } else if (geometry == PARALLEL && numCols > 0 && pixelWidth > 0.0f) {
        append("rFOV: %.2f mm\n", rFOV());
    }

    out += "\n======== CT Volume ========\n";
    append("Voxels (z, y, x): %d x %d x %d\n", numZ, numY, numX);
    append("Voxel size (z, y, x): %g x %g x %g mm\n", voxelHeight, voxelWidth, voxelWidth);
    if (offsetX != 0.0f || offsetY != 0.0f || offsetZ != 0.0f)
        append("Volume offset (z, y, x): %g, %g, %g mm\n", offsetZ, offsetY, offsetX);
    if (numZ > 0 && numY > 0 && numX > 0) {
        append("FOV (z, y, x): [%g, %g] x [%g, %g] x [%g, %g] mm\n", z_0() - 0.5f * voxelHeight,
               (numZ - 1) * voxelHeight + z_0() + 0.5f * voxelHeight, y_0() - 0.5f * voxelWidth,
               (numY - 1) * voxelWidth + y_0() + 0.5f * voxelWidth, x_0() - 0.5f * voxelWidth,
               (numX - 1) * voxelWidth + x_0() + 0.5f * voxelWidth);
    }

    out += "\n======== Reconstruction Settings ========\n";
    append("Projector: %s", (engineType == SF) ? "SF" : "VD");
    if (geometry == CONE && engineType == SF) {
        if (accurately <= 0.0f)
            out += "  |  accuracy: 0 rad (exact 3-tap)";
        else if (accurately >= float(PI * 0.5) - 1e-4f)
            append("  |  accuracy: %.4g rad (fast 2-tap)", accurately);
        else
            append("  |  accuracy: %.4g rad (%.1f deg)", accurately, accurately * (180.0f / float(PI)));
    }
    out += "\n";
    append("offsetScan: %s  |  doExtrapolation: %s", offsetScan ? "true" : "false", doExtrapolation ? "true" : "false");
    return out;
}

float parameters::u_0() { return col(0); }

float parameters::v_0() { return -(centerRow + rowShiftFromFilter) * pixelHeight; }

float parameters::phi_0() { return phi_start; }

float parameters::col(int i) {
    if (detectorType == CURVED)
        return (i - (centerCol + colShiftFromFilter)) * atan(pixelWidth / sdd);
    else
        return (i - (centerCol + colShiftFromFilter)) * pixelWidth;
}

float parameters::u(int i, int iphi) {
    if (detectorType == CURVED)
        return col(i);
    else if (normalizeConeAndFanCoordinateFunctions == true && (geometry == CONE || geometry == FAN))
        return col(i) / sdd;
    else
        return col(i);
}

float parameters::u_inv(float val) {
    if (detectorType == CURVED)
        return (val - u_0()) / atan(pixelWidth / sdd);
    else if (normalizeConeAndFanCoordinateFunctions == true && (geometry == CONE || geometry == FAN))
        return (sdd * val - u_0()) / pixelWidth;
    else
        return (val - u_0()) / pixelWidth;
}

float parameters::x_0() { return offsetX - 0.5 * float(numX - 1) * voxelWidth; }

float parameters::y_0() { return offsetY - 0.5 * float(numY - 1) * voxelWidth; }

float parameters::z_0() {
    if (geometry == PARALLEL || geometry == FAN) {
        return offsetZ - centerRow * pixelHeight;
    } else {
        return offsetZ - 0.5 * float(numZ - 1) * voxelHeight;
    }
}

uint64 parameters::projectionData_numberOfElements() { return uint64(numAngles) * uint64(numRows) * uint64(numCols); }
