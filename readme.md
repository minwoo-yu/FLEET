# FLEET: Faster LivermorE Engine for computed Tomography

FLEET is a high-performance PyTorch extension for fast 3D CT (Computed Tomography) reconstruction and processing on NVIDIA GPUs. It provides modular components for Filtered Backprojection (FBP), standalone filtering, and weighted backprojection.
This was modified based on the [LivermorE AI Projector for Computed Tomography (LEAP)](https://github.com/llnl/LEAP).

## Key Features
- **GPU Acceleration**: Core kernels written in CUDA for massive parallelism.
- **Modular Components**:
  - `fleet.fbp`: Complete Filtered Backprojection pipeline.
  - `fleet.filtering`: Projections filtering only (e.g., Ramp filter).
  - `fleet.backproj`: Backprojection operation
- **Geometric Flexibility**: Supports various CT geometries including Parallel, Fan, and Cone beam.

## Prerequisites

- **Python**: tested with 3.11 version
- **PyTorch**: tested with 2.7 version
- **CUDA Toolkit**: tested with 12.8 version
- **Compiler**: tested with GCC 11.4.0 version
- **OS**: currently supports **Linux** only

## Installation & Usage

```bash
pip install . --no-build-isolation
```

### Usage

FLEET provides two ways to use its functions. The **Projector class** is the recommended way for high-performance stateful processing.

#### 1. Recommended: Projector Class (similar to LEAP)

```python
import torch
import fleet

# Initialize Projector
projector = fleet.Projector()

# 1. Set Geometry (e.g., Cone-beam)
# set_conebeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, centerRow, centerCol, sod, sdd, detectorType)
projector.set_conebeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, centerRow, centerCol, 500.0, 1000.0, "flat") # or "curved"

# 2. Set Reconstruction Volume
# set_volume(numZ, numY, numX, voxelHeight, voxelWidth, offsetZ, offsetY, offsetX)
projector.set_volume(numZ, numY, numX, voxelHeight, voxelWidth)

# 3. Set Angles (in radians)
projector.set_angles(phis)

# 4. Processing Settings
projector.set_projector("SF") 
# SF (separable footprint-based: accurate, but slow) or VD (voxel-driven-based: fast, but less accurate)
projector.set_accuracy(1.0) 
# (e.g., 0 -> Recon all voxels with standard accuracy. np.pi/6 -> Switches to higher accuracy mode when half-cone angle > 30 deg)

# 5. Execute
volume = projector.fbp(projection)        # Filtered Backprojection
# volume = projector.backproj(projection) # Backprojection only
# projector.filtering(projection)         # Filtering only (in-place)
```

#### 2. Standalone Functions

```python
volume = fleet.fbp(
    projection, phis,                   # Tensors
    (numAngles, numRows, numCols),      # proj_shape
    (pixelHeight, pixelWidth),          # detector_size
    (numZ, numY, numX),                 # vol_shape
    (voxelHeight, voxelWidth),          # voxel_size 
    (centerRow, centerCol),             # center
    (sod, sdd),                         # geometry_dist
    (offsetZ, offsetY, offsetX),        # offset
    0, 0                                # geometry (0=CONE, 1=FAN, 2=PARALLEL), detectorType (0=FLAT, 1=CURVED)
)
```

### 3. Notes
In FLEET, “SF” is based on [3D Forward and Back-Projection for X-Ray CT Using Separable Footprints](https://ieeexplore.ieee.org/abstract/document/5482021), just like the original LEAP implementation, but with some modifications.
If there is a significant difference between the voxel size and the detector size, using "SF" mode is not recommended.
Also, "SF" mode may not be identical to LEAP as it has logic slightly different from LEAP's.

## Benchmark Performance

FLEET provides substantial throughput improvements over LEAP on NVIDIA GPUs (tested on the RTX A6000).

![Benchmark Results](benchmark_results.png)

## License

This project is licensed under the MIT License - see the LICENSE file for details.

Please cite this when you use this package:
```bibtex
@misc{yu2026encoreefficientnoisecontextaware,
      title={ENCORE: Efficient Noise Context-Aware Representation for Low-Dose CT Denoising}, 
      author={Minwoo Yu and N. Robert Bennett and Jongduk Baek and Adam S. Wang},
      year={2026},
      eprint={2608.10343},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2608.10343}, 
}
```
