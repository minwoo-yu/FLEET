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
// parameters c++ header which defines all the CT geometry and CT volume parameters
////////////////////////////////////////////////////////////////////////////////

#ifndef __PARAMETERS_H
#define __PARAMETERS_H

#include "fleet_defines.h"

/**
 *  parameters class
 * This class tracks all the LEAP parameters including: the CT geometry parameters, CT volume parameters.
 */

class parameters {
   public:
    parameters();
    parameters(const parameters& other);
    ~parameters();

    parameters& operator=(const parameters& other);

    void initialize();
    void printAll();
    void clearAll();
    bool allDefined(bool doPrint = true);
    bool geometryDefined(bool doPrint = true);
    bool volumeDefined(bool doPrint = true);
    float u_0();
    float v_0();
    float phi_0();
    float x_0();
    float y_0();
    float z_0();

    float col(int iCol);
    float row(int iRow);

    float u(int i, int iphi = -1);
    float u_inv(float val);
    float v(int i, int iphi = -1);

    float u_offset(int iphi = -1);
    float v_offset(int iphi = -1);

    bool normalizeConeAndFanCoordinateFunctions;
    // Scanner Parameters
    int geometry;
    int detectorType;
    int engineType;
    float sod, sdd;
    float pixelWidth, pixelHeight, angularRange;
    int numCols, numRows, numAngles;
    float centerCol, centerRow;
    float* phis;
    float phi_start, phi_end;
    float tau;  //, tiltAngle;
    float helicalPitch;
    float z_source_offset;
    float helicalFBPWeight;

    // Volume Parameters
    int numZ, numY, numX;
    float voxelHeight, voxelWidth;
    float offsetZ, offsetY, offsetX;
    float muCoeff;
    float rFOVspecified;

    // Reconstruction Parameters
    bool doExtrapolation;
    float accurately;
    int rampID;
    float FBPlowpass;
    float colShiftFromFilter;
    float rowShiftFromFilter;
    bool offsetScan;
    bool truncatedScan;

    float T_phi();
    float furthestFromCenter();
    float rFOV();

    uint64 projectionData_numberOfElements();
    uint64 volumeData_numberOfElements();

    // Enums
    enum geometry_list { CONE = 0, FAN = 1, PARALLEL = 2 };
    enum detectorType_list { FLAT = 0, CURVED = 1 };
    enum engineType_list { VD = 0, SF = 1 };

    void assign(const parameters& other);
};

#endif
