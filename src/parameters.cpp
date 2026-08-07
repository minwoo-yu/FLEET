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
// parameters c++ class which defines all the CT geometry and CT volume parameters
////////////////////////////////////////////////////////////////////////////////

#include "../include/parameters.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

using namespace std;

parameters::parameters() {
    phis = NULL;
    initialize();
}

void parameters::initialize() {
    doExtrapolation = true;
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
    accurately = PI * 0.5;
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
}

parameters::parameters(const parameters& other) {
    phis = NULL;
    initialize();
    assign(other);
}

parameters::~parameters() { clearAll(); }

parameters& parameters::operator=(const parameters& other) {
    if (this != &other) this->assign(other);
    return *this;
}

void parameters::assign(const parameters& other) {
    this->clearAll();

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
    this->helicalFBPWeight = other.helicalFBPWeight;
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
    this->normalizeConeAndFanCoordinateFunctions = other.normalizeConeAndFanCoordinateFunctions;
}

float parameters::u_offset(int iphi) { return 0.0f; }
float parameters::v_offset(int iphi) { return 0.0f; }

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
        return float(min(fabs(col(0)), fabs(col(numCols - 1))));
    } else if (geometry == FAN || geometry == CONE) {
        float alpha_right = col(0);
        float alpha_left = col(numCols - 1);
        if (detectorType == FLAT) {
            alpha_right = atanf(alpha_right / sdd);
            alpha_left = atanf(alpha_left / sdd);
        }

        if (offsetScan)
            return sod *
                   sin(max(fabs(alpha_right - float(atanf(tau / sod))), fabs(alpha_left - float(atanf(tau / sod)))));
        else
            return sod *
                   sin(min(fabs(alpha_right - float(atanf(tau / sod))), fabs(alpha_left - float(atanf(tau / sod)))));
    } else
        return float(1.0e16);
}

float parameters::furthestFromCenter() {
    if (numX <= 0 || numY <= 0 || voxelWidth <= 0.0) return rFOV();
    float x_max = (numX - 1) * voxelWidth + x_0();
    float y_max = (numY - 1) * voxelWidth + y_0();

    //*
    float temp;
    float retVal = x_0() * x_0() + y_0() * y_0();
    temp = x_max * x_max + y_0() * y_0();
    if (temp > retVal) retVal = temp;
    temp = y_max * y_max + x_0() * x_0();
    if (temp > retVal) retVal = temp;
    temp = x_max * x_max + y_max * y_max;
    if (temp > retVal) retVal = temp;

    return sqrtf(retVal);
    //*/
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
    if (detectorType == CURVED && geometry != CONE) {
        if (doPrint) printf("Error: curved detector only defined for cone-beam geometries\n");
        return false;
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

void parameters::clearAll() { phis = NULL; }

void parameters::printAll() {
    printf("\n");

    if (geometry == CONE) {
        if (detectorType == CURVED)
            printf("======== CT Cone-Beam Geometry (curved detector) ========\n");
        else
            printf("======== CT Cone-Beam Geometry ========\n");
    } else if (geometry == PARALLEL)
        printf("======== CT Parallel-Beam Geometry ========\n");
    else if (geometry == FAN)
        printf("======== CT Fan-Beam Geometry ========\n");

    printf("number of detector elements (rows, cols): %d x %d\n", numRows, numCols);
    if (phis != NULL && numAngles >= 2) {
        if (T_phi() < 0.0)
            printf("angular range: -%f degrees\n", angularRange);
        else
            printf("angular range: %f degrees\n", angularRange);
    }
    printf("detector pixel size: %f mm x %f mm\n", pixelHeight, pixelWidth);
    printf("center detector pixel: %f, %f\n", centerRow, centerCol);
    if (geometry == CONE || geometry == FAN) {
        printf("sod = %f mm\n", sod);
        printf("sdd = %f mm\n", sdd);
        if (tau != 0.0) printf("tau = %f mm\n", tau);
    }
    printf("\n");

    printf("======== CT Volume ========\n");
    printf("number of voxels (z, y, x): %d x %d x %d\n", numZ, numY, numX);
    printf("voxel size (z, y, x): %f mm x %f mm x %f mm\n", voxelHeight, voxelWidth, voxelWidth);
    if (offsetX != 0.0 || offsetY != 0.0 || offsetZ != 0.0)
        printf("volume offset (z, y, x): %f mm, %f mm, %f mm\n", offsetZ, offsetY, offsetX);
    printf("FOV: [%f, %f] x [%f, %f] x [%f, %f]\n", x_0() - 0.5 * voxelWidth,
           (numX - 1) * voxelWidth + x_0() + 0.5 * voxelWidth, y_0() - 0.5 * voxelWidth,
           (numY - 1) * voxelWidth + y_0() + 0.5 * voxelWidth, z_0() - 0.5 * voxelHeight,
           (numZ - 1) * voxelHeight + z_0() + 0.5 * voxelHeight);
    printf("\n");

    printf("======== Processing Settings ========\n");
    printf("GPU processing on device 0\n");

    printf("\n");
}

float parameters::u_0() { return col(0); }

float parameters::v_0() { return -(centerRow + rowShiftFromFilter) * pixelHeight; }

float parameters::phi_0() { return phi_start; }

float parameters::col(int i) {
    if (geometry == CONE && detectorType == CURVED)
        return (i - (centerCol + colShiftFromFilter)) * atan(pixelWidth / sdd);
    else
        return (i - (centerCol + colShiftFromFilter)) * pixelWidth;
}

float parameters::row(int i) { return (i - (centerRow + rowShiftFromFilter)) * pixelHeight; }

float parameters::u(int i, int iphi) {
    if (geometry == CONE && detectorType == CURVED)
        return col(i);
    else if (normalizeConeAndFanCoordinateFunctions == true && (geometry == CONE || geometry == FAN))
        return col(i) / sdd;
    else
        return col(i);
}

float parameters::u_inv(float val) {
    if (geometry == CONE && detectorType == CURVED)
        return (val - u_0()) / atan(pixelWidth / sdd);
    else if (normalizeConeAndFanCoordinateFunctions == true && (geometry == CONE || geometry == FAN))
        return (sdd * val - u_0()) / pixelWidth;
    else
        return (val - u_0()) / pixelWidth;
}

float parameters::v(int i, int iphi) {
    if (normalizeConeAndFanCoordinateFunctions == true && (geometry == CONE || geometry == FAN))
        return row(i) / sdd;
    else
        return row(i);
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

uint64 parameters::volumeData_numberOfElements() { return uint64(numX) * uint64(numY) * uint64(numZ); }
