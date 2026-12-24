# FLEET: Faster LivermorE Engine for computed Tomography

FLEET is a high-performance PyTorch extension for fast 3D CT (Computed Tomography) reconstruction and processing on NVIDIA GPUs. It provides modular components for Forward Projection, Filtered Backprojection (FBP), standalone filtering, and backprojection.
This was modified based on the [LivermorE AI Projector for Computed Tomography (LEAP)](https://github.com/llnl/LEAP)

## Key Features
- **GPU Acceleration**: Core kernels written in CUDA for massive parallelism.
- **Modular Components**:
  - `fleet.project`: Forward projection.
  - `fleet.fbp`: Complete Filtered Backprojection pipeline.
  - `fleet.filtering`: Projections filtering only (e.g., Ramp filter).
  - `fleet.backproj`: Backprojection.
- **Geometric Flexibility**: Supports various CT geometries including Parallel, Fan, and Cone beam.

## Prerequisites

- **Python**: tested with 3.11.12 version
- **PyTorch**: tested with 2.7.0 version
- **CUDA Toolkit**: tested with 12.8 version
- **Compiler**: tested with GCC 11.4.0 version
- **OS**: currently supports **Linux** only

## Installation & Usage

Access into folder FLEET -> pip install . --no-build-isolation

### Usage

FLEET provides two ways to use its functions. The **Projector class** is the recommended way for high-performance stateful processing.

#### 1. Recommended: Projector Class (similar to LEAP)
```python
import fleet

# Initialize Projector
projector = fleet.Projector()

# 1. Set Geometry (e.g., Cone-beam)
# set_conebeam(numAngles, numRows, numCols, detectorHeight, detectorWidth, centerRow, centerCol, sod, sdd, detectorType)
projector.set_conebeam(numAngles, numRows, numCols, detectorH, detectorW, centerR, centerC, 500.0, 1000.0, "flat") # or "curved"

# 2. Set Reconstruction Volume
# set_volume(numZ, numY, numX, voxelHeight, voxelWidth, offsetZ, offsetY, offsetX)
projector.set_volume(numZ, numY, numX, voxelH, voxelW)

# 3. Set Angles (in radians)
projector.set_angles(phis)

# 4. ETC settings
projector.set_projector("SF") 
# SF (separable footprint-based accurate, but slow) or VD (voxel-driven-based fast, but less accurate, support backprojection only (will be further expanded))
projector.set_accuracy(1) 
# (eg. 0 -> Recon all voxels with relatively high accuracy. math.pi/6 -> Switches to a more accurate mode only when the half-cone angle is greater than 30deg.)  
projector.set_offsetScan(True) 
# (e.g., half detector offset scan)

# 5. Execute
projection = projector.project(volume)    # Forward Projection
volume = projector.fbp(projection)         # Filtered BackProjection
# volume = projector.backproj(projection)  # Backprojection only
# projector.filtering(projection)          # Filtering only (in-place)
```


#### 2. Standalone Functions

```python
# Forward Projection
projection = fleet.project(
    volume, phis,                    # Tensors
    (numAngles, numRows, numCols),   # proj_shape
    (pixelHeight, pixelWidth),       # detector_size
    (numZ, numY, numX),              # vol_shape
    (voxelHeight, voxelWidth),       # voxel_size 
    (centerRow, centerCol),          # center
    (sod, sdd),                      # geometry_dist
    (offsetZ, offsetY, offsetX),     # offset
    2, 0                             # geometry (0=CONE, 1=FAN, 2=PARALLEL), detectorType (0=FLAT, 1=CURVED)
)

# Filtered Backprojection
volume = fleet.fbp(
    projection, phis,                # Tensors
    (numAngles, numRows, numCols),   # proj_shape
    (pixelHeight, pixelWidth),       # detector_size
    (numZ, numY, numX),              # vol_shape
    (voxelHeight, voxelWidth),       # voxel_size 
    (centerRow, centerCol),          # center
    (sod, sdd),                      # geometry_dist
    (offsetZ, offsetY, offsetX),     # offset
    2, 0                             # geometry (0=CONE, 1=FAN, 2=PARALLEL), detectorType (0=FLAT, 1=CURVED)
)
```

### 3. Notes

- **Autograd Support:** Both `Projector.project` / `Projector.backproj` and the standalone `fleet.project` / `fleet.backproj` support PyTorch autograd (adjoint pair) when `requires_grad=True`, enabling iterative reconstruction such as FISTA-TV. (`fbp` and `filtering` do not support autograd and modify `projection` in-place.)

- In FLEET, “SF” is based on [3D Forward and Back-Projection for X-Ray CT Using Separable Footprints](https://ieeexplore.ieee.org/abstract/document/5482021), just like the original LEAP implementation, but with some modifications.
If there is a significant difference between the voxel size and the detector size, I do not recommend using this.
Also, "SF" mode may not be identical to LEAP. 
It includes the following additional features and differs slightly from LEAP's logic.

## Benchmark Performance

FLEET provides substantial throughput improvements over LEAP on NVIDIA GPUs (tested on the RTX A6000).

![Benchmark Results](benchmark_results.png)
## License

This project is licensed under the MIT License - see the LICENSE file for details.
